# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for TensioActorPool: the options its actors are created with, and the pool a batch makes for itself.

The actor class is replaced by a recorder, so nothing here starts Ray. The batches of the other test modules
take their actors from real pools.
"""
from types import SimpleNamespace

import pytest

from tensio.training.actor import TensioActorPool
from tensio.training.batch import BatchInitError, TensioProblemBatch
from tensio.training.sources import FileSource, InitResult

_GIB = 1024**3


class _RecordingActorClass:
    """Stands in for TensioProblemRay: keeps the options of each actor it is asked for."""

    def __init__(self):
        self.created: list[dict] = []

    def options(self, **options):
        def remote():
            self.created.append(options)
            return SimpleNamespace(initialize=SimpleNamespace(remote=lambda **kwargs: kwargs["source"].label))

        return SimpleNamespace(remote=remote)


@pytest.fixture
def actor_class(monkeypatch) -> _RecordingActorClass:
    recorder = _RecordingActorClass()
    monkeypatch.setattr("tensio.training.actor.TensioProblemRay", recorder)
    return recorder


class TestOptions:
    def test_default_actors_are_one_cpu_and_one_gib(self, actor_class):
        pool = TensioActorPool()
        assert actor_class.created == [{"num_cpus": 1, "memory": _GIB}]
        assert len(pool.actors) == pool.max_actors == 1

    def test_there_are_max_actors_actors(self, actor_class):
        pool = TensioActorPool(max_actors=4)
        assert len(pool.actors) == len(actor_class.created) == 4

    def test_the_size_of_an_actor_is_adjustable(self, actor_class):
        TensioActorPool(cpus_per_actor=0, memory_per_actor_gb=0.25, max_actors=2)
        assert actor_class.created == [{"num_cpus": 0, "memory": _GIB // 4}] * 2

    def test_the_pypowsybl_heap_is_given_in_megabytes(self, actor_class):
        """pypowsybl fails to parse a fractional size such as -Xmx0.5G."""
        TensioActorPool(memory_per_actor_gb=1.5, pypowsybl_xmx_gb=0.5)
        assert actor_class.created[0]["runtime_env"] == {"env_vars": {"GRAALVM_OPTIONS": "-Xmx512m"}}

    def test_env_vars_reach_the_actors_along_with_the_heap(self, actor_class):
        TensioActorPool(memory_per_actor_gb=5, pypowsybl_xmx_gb=4, env_vars={"JAX_ENABLE_X64": "1"})
        assert actor_class.created[0]["runtime_env"] == {
            "env_vars": {"JAX_ENABLE_X64": "1", "GRAALVM_OPTIONS": "-Xmx4096m"}}

    @pytest.mark.parametrize("sizes, message", [
        ({"cpus_per_actor": -1}, "cpus_per_actor"),
        ({"memory_per_actor_gb": 0}, "memory_per_actor_gb"),
        ({"max_actors": 0}, "max_actors"),
        ({"pypowsybl_xmx_gb": 0}, "pypowsybl_xmx_gb"),
        ({"memory_per_actor_gb": 1, "pypowsybl_xmx_gb": 2}, "at most memory_per_actor_gb"),
    ])
    def test_a_wrong_size_is_refused(self, actor_class, sizes, message):
        with pytest.raises(ValueError, match=message):
            TensioActorPool(**sizes)
        assert actor_class.created == []


class TestBatch:
    """The pool of a batch, the loading of the members left out: every source fails."""

    @pytest.fixture
    def sources(self, monkeypatch) -> list[FileSource]:
        monkeypatch.setattr("tensio.training.batch.ray.get",
                            lambda labels: [InitResult(False, label, "ValueError", "no") for label in labels])
        return [FileSource(f"{name}.xiidm", "lines.csv", "shunts.csv", "zones.csv", None, name=name)
                for name in ("a", "b", "c")]

    def test_a_batch_without_a_pool_makes_one_actor_per_source(self, actor_class, sources):
        with pytest.raises(BatchInitError, match="no batch member loaded"):
            TensioProblemBatch.create(sources)
        assert actor_class.created == [{"num_cpus": 1, "memory": _GIB}] * 3

    def test_a_batch_takes_the_first_actors_of_the_pool_it_is_given(self, actor_class, sources):
        pool = TensioActorPool(memory_per_actor_gb=0.5, max_actors=4)
        with pytest.raises(BatchInitError, match="ValueError=3"):
            TensioProblemBatch.create(sources, pool)
        assert len(actor_class.created) == 4  # the pool's, none added for the batch

    def test_a_pool_smaller_than_the_batch_is_refused(self, actor_class, sources):
        with pytest.raises(ValueError, match=r"2 actor\(s\) for 3 source\(s\)"):
            TensioProblemBatch.create(sources, TensioActorPool(max_actors=2))

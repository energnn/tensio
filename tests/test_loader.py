# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for TensioProblemLoader.

TensioProblemLoader depends on external services (ProblemDataset) and Ray actors. These are replaced with
lightweight fakes so the iterator protocol, batch-count arithmetic, and the actor-download orchestration
(hand each actor its instance metadata; skip a slice whose actors all fail) can be verified in isolation
(no network, no Ray). The actual download+load runs on the actor (TensioProblemBatch.create ->
FeatureStoreSource), which is mocked here.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from energnn.graph import GraphStructure

from tensio.graphs import TensioInputStructure, TensioOutputStructure
from tensio.training.actor import TensioProblemRay
from tensio.training.batch import BatchInitError, TensioProblemBatch
from tensio.process import LeverParameters, LossParameters, SimulationParameters
from tensio.training.loader import TensioProblemLoader
from tensio.training.sources import FeatureStoreSource

# Minimal GraphShape-compatible dict (no hyper-edge sets, 0 addresses).
_EMPTY_SHAPE = {"hyper_edge_sets": {}, "addresses": 0}
_CONTEXT_SHAPE = {"hyper_edge_sets": {"buses": [15], "lines": [20], "two_windings_transformers": [4]}, "addresses": 0}
# Sentinel client config the loader forwards to the (mocked) batch creator for the actors to build a client.
_FS_CFG = {"_target_": "fake.FeatureStoreClient"}

BATCH_SIZE = 2

_CREATE = "create"  # the batch factory the loader calls (patched per test)


def _meta(storage_path: str):
    """A stand-in for a feature-store instance metadata row."""
    return SimpleNamespace(
        name=storage_path, config_id="cfg", code_version=1, storage_path=storage_path
    )


def _dataset(storage_paths: list[str]):
    """A stand-in ProblemDataset exposing exactly what TensioProblemLoader reads."""
    instances = [_meta(p) for p in storage_paths]
    return SimpleNamespace(
        instances=instances,
        size=len(instances),
        context_max_shape=_CONTEXT_SHAPE,
        decision_max_shape=_EMPTY_SHAPE,
    )


def _actor_pool(max_actors: int):
    """A stand-in TensioActorPool whose actors are mocks: no Ray."""
    return SimpleNamespace(actors=[MagicMock(spec=TensioProblemRay) for _ in range(max_actors)], max_actors=max_actors)


def _make_loader(storage_paths, *, batch_size=BATCH_SIZE, shuffle=False, seed=0, context_metrics=False, **kwargs):
    """Build a TensioProblemLoader with a fake dataset. Downloads happen on the actors (mocked), so no client
    stub is needed; feature_store_cfg is a sentinel the loader forwards to the batch creator."""
    return TensioProblemLoader(
        batch_size=batch_size,
        dataset=_dataset(storage_paths),
        actor_pool=_actor_pool(batch_size),
        shuffle=shuffle,
        seed=seed,
        feature_store_cfg=_FS_CFG,
        context_metrics=context_metrics,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# __init__ / __len__
# ---------------------------------------------------------------------------


class TestInit:
    def test_len_exact_multiple(self):
        assert len(_make_loader([f"p{i}" for i in range(6)], batch_size=2)) == 3

    def test_len_with_remainder(self):
        assert len(_make_loader([f"p{i}" for i in range(5)], batch_size=2)) == 3  # ceil(5/2)

    def test_len_single_instance(self):
        assert len(_make_loader(["p0"], batch_size=2)) == 1

    def test_len_empty_dataset(self):
        assert len(_make_loader([], batch_size=2)) == 0

    def test_batch_size_stored(self):
        assert _make_loader(["p0"], batch_size=3).batch_size == 3

    def test_a_pool_smaller_than_the_batch_size_is_refused(self):
        with pytest.raises(ValueError, match=r"2 actor\(s\) for a batch size of 3"):
            TensioProblemLoader(batch_size=3, dataset=_dataset(["p0"]), actor_pool=_actor_pool(2))

    def test_loaders_given_the_same_pool_share_its_actors(self):
        """A train and a validation loader on one pool: their batches are created on the same actors, the
        smaller batch size on the first of them."""
        actor_pool = _actor_pool(4)
        train = TensioProblemLoader(batch_size=4, dataset=_dataset(["p0"]), actor_pool=actor_pool)
        val = TensioProblemLoader(batch_size=2, dataset=_dataset(["p1"]), actor_pool=actor_pool)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()) as create:
            next(iter(train))
            next(iter(val))
        assert [call.args[1] for call in create.call_args_list] == [actor_pool, actor_pool]

    def test_jit_pad_shapes_are_the_context_maxima(self):
        """buses, and lines + 2WTs, of the dataset's max context shape (upper bounds of the monitored ones)."""
        assert _make_loader(["p0"]).jit_pad_shapes == {"n_bus": 15, "n_branch": 24, "levers": {}}


# ---------------------------------------------------------------------------
# __iter__
# ---------------------------------------------------------------------------


class TestIter:
    def test_returns_self(self):
        loader = _make_loader(["p0", "p1"])
        assert iter(loader) is loader

    def test_resets_step_counter(self):
        loader = _make_loader(["p0", "p1"])
        loader.current_step = 99
        iter(loader)
        assert loader.current_step == 0

    def test_shuffle_reorders_instances(self):
        loader = _make_loader([f"p{i}" for i in range(10)], shuffle=True, seed=42)
        before = [m.storage_path for m in loader.dataset.instances]
        iter(loader)
        assert [m.storage_path for m in loader.dataset.instances] != before

    def test_no_shuffle_preserves_order(self):
        loader = _make_loader([f"p{i}" for i in range(10)], shuffle=False)
        before = [m.storage_path for m in loader.dataset.instances]
        iter(loader)
        assert [m.storage_path for m in loader.dataset.instances] == before


# ---------------------------------------------------------------------------
# __next__
# ---------------------------------------------------------------------------


class TestNext:
    def test_stop_iteration_when_exhausted(self):
        loader = _make_loader(["p0"], batch_size=1)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()):
            next(loader)
        with pytest.raises(StopIteration):
            next(loader)

    def test_next_returns_batch(self):
        mock_batch = MagicMock(spec=TensioProblemBatch)
        loader = _make_loader(["p0", "p1"], batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=mock_batch):
            assert next(loader) is mock_batch

    def test_advances_step_by_batch_size(self):
        loader = _make_loader([f"p{i}" for i in range(4)], batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()):
            next(loader)
        assert loader.current_step == 2

    def test_passes_metadata_pad_shapes_and_cfg(self):
        """The loader hands the batch creator plain metadata dicts (name/config_id/code_version/
        storage_path) for the actors to download themselves, plus the dataset-max jit padding and the
        client config — no driver-side download."""
        loader = _make_loader(["a", "b"], batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()) as create:
            next(loader)
        (sources, actor_pool), kw = create.call_args.args, create.call_args.kwargs
        assert actor_pool is loader.actor_pool
        assert all(isinstance(s, FeatureStoreSource) for s in sources)
        assert [s.meta["name"] for s in sources] == ["a", "b"]
        assert [s.meta["storage_path"] for s in sources] == ["a", "b"]
        assert all(set(s.meta) == {"name", "config_id", "code_version", "storage_path"} for s in sources)
        assert all(s.feature_store_cfg is _FS_CFG for s in sources)
        assert kw["jit_pad_shapes"] == loader.jit_pad_shapes
        assert kw["context_metrics"] is False
        # the instances keep their own
        assert kw["lever_parameters"] is None and kw["simulation_parameters"] is None and kw["loss_parameters"] is None

    def test_passes_run_parameters(self):
        """The run's parameters, those of the three blocks, go to the batch creator as they are, for the
        actors to use them at load."""
        run = {"lever_parameters": LeverParameters(shunts={"beta": 2.0}),
               "simulation_parameters": SimulationParameters(retreat_scale=0.1),
               "loss_parameters": LossParameters(lambda_j=0.5)}
        loader = _make_loader(["a", "b"], batch_size=2, **run)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()) as create:
            next(loader)
        for name, parameters in run.items():
            assert create.call_args.kwargs[name] is parameters, name

    def test_passes_context_metrics_flag(self):
        loader = _make_loader(["a", "b"], batch_size=2, context_metrics=True)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, return_value=MagicMock()) as create:
            next(loader)
        assert create.call_args.kwargs["context_metrics"] is True

    def test_skips_slice_when_all_downloads_fail(self):
        """create raises BatchInitError when every actor's download failed; the loader reports that slice
        and returns the next non-empty batch instead of ending the epoch."""
        good = MagicMock(spec=TensioProblemBatch)
        loader = _make_loader([f"p{i}" for i in range(4)], batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, side_effect=[BatchInitError("all failed"), good]) as create:
            assert next(loader) is good      # first slice all-failed -> skipped -> second returned
        assert create.call_count == 2
        assert loader.current_step == 4      # advanced past BOTH slices

    def test_stop_iteration_when_every_slice_fails(self):
        """If every slice all-fails, the loader advances through the dataset and finally raises
        StopIteration rather than looping forever."""
        loader = _make_loader([f"p{i}" for i in range(4)], batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _CREATE, side_effect=BatchInitError("all failed")):
            with pytest.raises(StopIteration):
                next(loader)


# ---------------------------------------------------------------------------
# context_structure / decision_structure
# ---------------------------------------------------------------------------


class TestStructureProperties:
    def test_context_structure_is_graph_structure(self):
        assert isinstance(_make_loader(["p0"]).context_structure, GraphStructure)

    def test_decision_structure_is_graph_structure(self):
        assert isinstance(_make_loader(["p0"]).decision_structure, GraphStructure)

    def test_context_structure_is_module_level_constant(self):
        assert _make_loader(["p0"]).context_structure is TensioInputStructure

    def test_decision_structure_is_module_level_constant(self):
        assert _make_loader(["p0"]).decision_structure is TensioOutputStructure

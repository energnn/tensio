# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for TensioProblemLoader, the loader of a list of networks.

The iterator protocol, the batch-count arithmetic and what the loader hands its batches are checked without
Ray: the batch factory is replaced with a fake, so no problem is built. A last class runs the real thing on
three IEEE-118 variants.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
from energnn.graph import GraphShape, GraphStructure

from tensio.graphs import TensioInputStructure, TensioOutputStructure
from tensio.process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters
from tensio.training import TensioProblemBatch, TensioProblemLoader
from tensio.training.actor import TensioProblemRay
from tensio.training.batch import BatchInitError
from tensio.training.sources import NetworkSource
from tests.from_files import loss_selection, run_parameters

BATCH_SIZE = 2

_FROM_SOURCES = "_from_sources"  # the batch factory the loader calls (patched per test)


def _shape(n_buses: int, n_shunts: int) -> tuple[GraphShape, GraphShape]:
    """The context and decision shapes a fake batch was padded to."""
    def shape(**sizes):
        return GraphShape(hyper_edge_sets={key: jnp.asarray(n) for key, n in sizes.items()}, addresses=jnp.asarray(0))

    return (shape(buses=n_buses, lines=20, two_windings_transformers=4), shape(controllable_shunts=n_shunts))


def _fake_batch(n_buses: int = 15, n_shunts: int = 3):
    batch = MagicMock(spec=TensioProblemBatch)
    batch.max_context_shape, batch.max_zero_decision_shape = _shape(n_buses, n_shunts)
    return batch


def _actor_pool(max_actors: int):
    """A stand-in TensioActorPool whose actors are mocks: no Ray."""
    return SimpleNamespace(actors=[MagicMock(spec=TensioProblemRay) for _ in range(max_actors)], max_actors=max_actors)


def _networks(n: int) -> list:
    return [MagicMock(spec=pn.Network, id=f"n{i}") for i in range(n)]


def _make_loader(n_networks: int, *, batch_size=BATCH_SIZE, measured=None, **kwargs) -> TensioProblemLoader:
    """A loader of *n_networks* stand-in networks, its pool mocked. *measured* are the batches the
    construction builds to measure the shapes of the dataset (one fake batch per slice by default)."""
    measured = [_fake_batch() for _ in range(-(-n_networks // batch_size))] if measured is None else measured
    with patch.object(TensioProblemBatch, _FROM_SOURCES, side_effect=measured):
        return TensioProblemLoader(_networks(n_networks), batch_size, actor_pool=_actor_pool(batch_size), **kwargs)


def _labels(sources) -> list[str]:
    return [source.label for source in sources]


# ---------------------------------------------------------------------------
# __init__ / __len__
# ---------------------------------------------------------------------------


class TestInit:
    def test_len_exact_multiple(self):
        assert len(_make_loader(6, batch_size=2)) == 3

    def test_len_with_remainder(self):
        assert len(_make_loader(5, batch_size=2)) == 3  # ceil(5/2)

    def test_len_single_network(self):
        assert len(_make_loader(1, batch_size=2)) == 1

    def test_batch_size_stored(self):
        assert _make_loader(1, batch_size=3).batch_size == 3

    def test_no_network_is_refused(self):
        with pytest.raises(ValueError, match="at least one network"):
            TensioProblemLoader([], 2, actor_pool=_actor_pool(2))

    def test_one_network_is_not_a_list_of_networks(self):
        with pytest.raises(TypeError, match=r"\[network\]"):
            TensioProblemLoader(MagicMock(spec=pn.Network), 2)

    def test_a_pool_smaller_than_the_batch_size_is_refused(self):
        with pytest.raises(ValueError, match=r"2 actor\(s\) for a batch size of 3"):
            TensioProblemLoader(_networks(4), 3, actor_pool=_actor_pool(2))

    def test_loaders_given_the_same_pool_share_its_actors(self):
        """A train and a validation loader on one pool: their batches are created on the same actors, the
        smaller batch size on the first of them."""
        actor_pool = _actor_pool(4)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, side_effect=lambda *a, **k: _fake_batch()) as from_sources:
            train = TensioProblemLoader(_networks(1), 4, actor_pool=actor_pool)
            val = TensioProblemLoader(_networks(1), 2, actor_pool=actor_pool)
            next(iter(train))
            next(iter(val))
        assert [call.kwargs["actor_pool"] for call in from_sources.call_args_list] == [actor_pool] * 4

    def test_every_problem_is_built_once_to_measure_the_dataset(self):
        """The construction builds each slice once, padded to its own largest member, and keeps the largest
        context and decision of all: what every batch is padded to afterwards."""
        actor_pool = _actor_pool(2)
        measured = [_fake_batch(15, 3), _fake_batch(40, 2), _fake_batch(12, 7)]
        with patch.object(TensioProblemBatch, _FROM_SOURCES, side_effect=measured) as from_sources:
            loader = TensioProblemLoader(_networks(5), 2, actor_pool=actor_pool)
        assert [_labels(call.args[0]) for call in from_sources.call_args_list] == [["n0", "n1"], ["n2", "n3"], ["n4"]]
        for call in from_sources.call_args_list:
            assert call.kwargs["context_max_shape"] is None and call.kwargs["zero_decision_max_shape"] is None
            assert call.kwargs["jit_pad_shapes"] is None and call.kwargs["actor_pool"] is actor_pool
        assert int(loader.context_max_shape["hyper_edge_sets"]["buses"]) == 40
        assert int(loader.decision_max_shape["hyper_edge_sets"]["controllable_shunts"]) == 7

    def test_jit_pad_shapes_are_the_measured_maxima(self):
        """buses, and lines + 2WTs, of the largest context (upper bounds of the monitored ones), and the
        levers of the largest decision."""
        assert _make_loader(1).jit_pad_shapes == {"n_bus": 15, "n_branch": 24, "levers": {"controllable_shunts": 3}}

    def test_a_slice_that_cannot_be_built_is_not_measured(self):
        loader = _make_loader(4, measured=[BatchInitError("all failed"), _fake_batch(9, 1)])
        assert loader.jit_pad_shapes["n_bus"] == 9

    def test_no_problem_built_is_an_error(self):
        with pytest.raises(BatchInitError, match="no problem of the loader could be built"):
            _make_loader(4, measured=[BatchInitError("all failed"), BatchInitError("all failed")])

    def test_descriptions_go_to_every_source(self):
        """The parameters are those of all the problems; a selection is one for all or one per network."""
        run = {"lever_parameters": LeverParameters(shunts={"beta": 2.0}),
               "simulation_parameters": SimulationParameters(retreat_scale=0.1),
               "loss_parameters": LossParameters(lambda_j=0.5)}
        per_network, for_all = [LeverSelection(lines=True), LeverSelection(zones=False)], LossSelection(min_nominal_v=200.0)
        loader = _make_loader(2, lever_selection=per_network, loss_selection=for_all, **run)
        assert all(isinstance(source, NetworkSource) for source in loader.sources)
        assert [source.lever_selection for source in loader.sources] == per_network
        for source in loader.sources:
            assert source.loss_selection is for_all
            for name, parameters in run.items():
                assert getattr(source, name) is parameters, name


# ---------------------------------------------------------------------------
# __iter__
# ---------------------------------------------------------------------------


class TestIter:
    def test_returns_self(self):
        loader = _make_loader(2)
        assert iter(loader) is loader

    def test_resets_step_counter(self):
        loader = _make_loader(2)
        loader.current_step = 99
        iter(loader)
        assert loader.current_step == 0

    def test_shuffle_reorders_the_problems(self):
        loader = _make_loader(10, shuffle=True, seed=42)
        before = _labels(loader.sources)
        iter(loader)
        assert _labels(loader.sources) != before and sorted(_labels(loader.sources)) == sorted(before)

    def test_shuffle_depends_on_the_seed_only(self):
        orders = []
        for _ in range(2):
            loader = _make_loader(10, shuffle=True, seed=42)
            iter(loader)
            orders.append(_labels(loader.sources))
        assert orders[0] == orders[1]

    def test_no_shuffle_preserves_order(self):
        loader = _make_loader(10, shuffle=False)
        iter(loader)
        assert _labels(loader.sources) == [f"n{i}" for i in range(10)]


# ---------------------------------------------------------------------------
# __next__
# ---------------------------------------------------------------------------


class TestNext:
    def test_stop_iteration_when_exhausted(self):
        loader = _make_loader(1, batch_size=1)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, return_value=MagicMock()):
            next(loader)
        with pytest.raises(StopIteration):
            next(loader)

    def test_next_returns_batch(self):
        mock_batch = MagicMock(spec=TensioProblemBatch)
        loader = _make_loader(2, batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, return_value=mock_batch):
            assert next(loader) is mock_batch

    def test_advances_step_by_batch_size(self):
        loader = _make_loader(4, batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, return_value=MagicMock()):
            next(loader)
        assert loader.current_step == 2

    def test_passes_its_networks_actors_and_pad_shapes(self):
        """A batch gets its slice of the networks, the loader's actors and the shapes of the whole dataset."""
        loader = _make_loader(3, batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, return_value=MagicMock()) as from_sources:
            next(loader)
            next(loader)
        first, second = from_sources.call_args_list
        assert _labels(first.args[0]) == ["n0", "n1"] and _labels(second.args[0]) == ["n2"]
        for call in (first, second):
            assert call.kwargs["actor_pool"] is loader.actor_pool
            assert call.kwargs["context_max_shape"] is loader.context_max_shape
            assert call.kwargs["zero_decision_max_shape"] is loader.decision_max_shape
            assert call.kwargs["jit_pad_shapes"] == loader.jit_pad_shapes
            assert call.kwargs["context_metrics"] is False

    def test_passes_context_metrics_flag(self):
        loader = _make_loader(2, batch_size=2, context_metrics=True)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, return_value=MagicMock()) as from_sources:
            next(loader)
        assert from_sources.call_args.kwargs["context_metrics"] is True

    def test_skips_slice_when_every_member_fails(self):
        """The batch factory raises BatchInitError when every member failed to load; the loader reports that
        slice and returns the next non-empty batch instead of ending the epoch."""
        good = MagicMock(spec=TensioProblemBatch)
        loader = _make_loader(4, batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, side_effect=[BatchInitError("all failed"), good]) as create:
            assert next(loader) is good      # first slice all-failed -> skipped -> second returned
        assert create.call_count == 2
        assert loader.current_step == 4      # advanced past BOTH slices

    def test_stop_iteration_when_every_slice_fails(self):
        """If every slice all-fails, the loader advances through the dataset and finally raises
        StopIteration rather than looping forever."""
        loader = _make_loader(4, batch_size=2)
        iter(loader)
        with patch.object(TensioProblemBatch, _FROM_SOURCES, side_effect=BatchInitError("all failed")):
            with pytest.raises(StopIteration):
                next(loader)


# ---------------------------------------------------------------------------
# context_structure / decision_structure
# ---------------------------------------------------------------------------


class TestStructureProperties:
    def test_context_structure_is_graph_structure(self):
        assert isinstance(_make_loader(1).context_structure, GraphStructure)

    def test_decision_structure_is_graph_structure(self):
        assert isinstance(_make_loader(1).decision_structure, GraphStructure)

    def test_context_structure_is_module_level_constant(self):
        assert _make_loader(1).context_structure is TensioInputStructure

    def test_decision_structure_is_module_level_constant(self):
        assert _make_loader(1).decision_structure is TensioOutputStructure


# ---------------------------------------------------------------------------
# The real thing: networks in, batches out
# ---------------------------------------------------------------------------


class TestOnNetworks:
    def test_iterates_over_batches_padded_to_the_whole_dataset(self, actor_pool, ieee118_variant_data):
        """Three IEEE-118 variants of 13, 10 and 10 controllable shunts, two per batch: every batch is padded
        to the largest of the three, the second batch included, which only holds a smaller one; an epoch
        yields each problem once and the next epoch starts again from the same networks, left untouched."""
        members = [*ieee118_variant_data, ieee118_variant_data[1]]
        cfg = members[0][4]
        networks = [pn.load(network_path) for network_path, *_ in members]
        shunts_before = [network.get_shunt_compensators(all_attributes=True).copy() for network in networks]
        loader = TensioProblemLoader(
            networks, BATCH_SIZE, actor_pool=actor_pool,
            lever_selection=[LeverSelection.from_csv(lines_path=lines_path, shunts_path=shunts_path,
                                                     secondary_voltage_control_path=zones_path)
                             for _, lines_path, shunts_path, zones_path, _ in members],
            loss_selection=loss_selection(cfg), **run_parameters(cfg))

        assert len(loader) == 2 and loader.jit_pad_shapes["levers"]["controllable_shunts"] == 13
        for _ in range(2):  # two epochs
            names = []
            for batch in loader:  # used before the next one is asked for: the batches share the loader's actors
                names.append(batch.names)
                assert isinstance(batch, TensioProblemBatch) and batch.failures == []
                decision, _ = batch.get_zero_decision()
                assert decision.hyper_edge_sets["controllable_shunts"].n_obj == 13
                assert batch.context.hyper_edge_sets["controllable_shunts"].n_obj == 13
                scores, _ = batch.get_score(decision=decision)
                gradient, _ = batch.get_gradient(decision=decision)
                assert np.all(np.isfinite(scores)) and gradient.is_batch
            assert names == [[networks[0].id, networks[1].id], [networks[2].id]]
        for network, before in zip(networks, shunts_before):
            pd.testing.assert_frame_equal(network.get_shunt_compensators(all_attributes=True), before)

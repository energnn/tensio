# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for TensioProblemBatch and TensioProblemRay.

Requires Ray (initialized once per session via the ``ray_session`` fixture).
The batch is built with ``BATCH_SIZE`` copies of the same IEEE-118 network,
which is enough to exercise collation, separation, and parallel evaluation.
"""

import os
import re

import numpy as np
import pytest
import ray
from energnn.graph import Graph, GraphStructure, HyperEdgeSet, collate_graphs
from omegaconf import DictConfig

from tensio.graphs import TensioInputStructure, TensioOutputStructure
from tensio.training.actor import TensioProblemRay
from tensio.training.batch import BatchInitError, TensioProblemBatch
from tensio.training.lever_metrics import SWITCH_COUNTS, aggregate_switching_counts, member_lever_metrics
from tensio.training.metrics import gradient_norm_metrics, merge_member_metrics, numeric_metrics
from tensio.training.sources import FeatureStoreSource, FileSource, InitResult

_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "loss": {
            "min_nominal_v": 200.0,
            "epsilon_i": 0.05,
            "epsilon_v": 0.05,
            "lambda_i": 1.0,
            "lambda_v": 1.0,
            "lambda_j": 0.01,
        },
    }
)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_TESTS_DIR)
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")

BATCH_SIZE = 3  # number of problem instances in the batch


class _FakeRemoteMethod:
    def remote(self, **kwargs):
        return kwargs["source"].label


class _FakeEnv:
    initialize = _FakeRemoteMethod()


# ---------------------------------------------------------------------------
# Session-level Ray initialisation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ray_session():
    """Start a local Ray cluster for the test session if not already running."""
    if not ray.is_initialized():
        # Pin working_dir to the project root so Ray's uv hook can find
        # pyproject.toml regardless of the cwd pytest was launched from
        # (PyCharm uses tests/ as cwd). Excludes skip huge data/output dirs.
        ray.init(
            ignore_reinit_error=True,
            num_cpus=BATCH_SIZE + N_VARIANTS + 1,
            runtime_env={
                "working_dir": _PROJECT_ROOT,
                "excludes": [
                    "/data/",
                    "/scripts/*/outputs/",
                    "/.pytest_cache/",
                    "/.ruff_cache/",
                    "/src/*.egg-info/",
                ],
            },
        )
    yield
    # Ray is shut down automatically at process exit; no explicit shutdown here
    # to avoid breaking other tests that may still need the cluster.


# ---------------------------------------------------------------------------
# Batch fixture — built once per module, reused across all test classes
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def batch(ray_session) -> TensioProblemBatch:
    """Create a TensioProblemBatch from BATCH_SIZE copies of the IEEE-118 network."""
    envs = [TensioProblemRay.remote() for _ in range(BATCH_SIZE)]
    sources = [FileSource(_NETWORK_PATH, _LINES_PATH, _SHUNTS_PATH, _SECONDARY_VOLTAGE_CONTROL_PATH, _CFG)
               for _ in range(BATCH_SIZE)]
    return TensioProblemBatch.create(envs, sources, context_metrics=True)


@pytest.fixture(scope="module")
def zero_decision(batch: TensioProblemBatch) -> Graph:
    zd, _ = batch.get_zero_decision()
    return zd


def test_numeric_metrics_drops_nonnumeric_leaves():
    """numeric_metrics keeps numeric leaves (incl. the numeric retreat flag) and drops a retreated
    gradient's string 'error' message — so the trainer's MlflowTracker never calls np.isnan on a string.
    Pure function, no Ray. Regression for the real-data 'ufunc isnan not supported' TypeError."""

    raw = {
        "compute_gradient/retreat": [True, False],
        "compute_gradient/error": ["PyPowsyblError: Invalid pilot point target voltage for zone 'Z1'", np.nan],
        "compute_gradient/time": [0.1, 0.2],
        "compute_score/score": [1.0, np.nan],
    }
    clean = numeric_metrics(raw)
    assert "compute_gradient/error" not in clean  # the string leaf is dropped
    assert set(clean) == {"compute_gradient/retreat", "compute_gradient/time", "compute_score/score"}
    for v in clean.values():
        np.isnan(np.asarray(v, dtype=float))  # tracker-safe (mimics run_append); must not raise


def _assert_per_member_lists(metrics: dict, n_members: int) -> None:
    """Every metric is one value per member, except the cross-member statistics of the binary families'
    switching counts (``levers/<family>/<count>/<stat>``), which are scalars."""
    switching = re.compile(rf"^levers/[^/]+/({'|'.join(SWITCH_COUNTS)})/[^/]+$")
    for key, value in metrics.items():
        if switching.match(key):
            assert np.ndim(value) == 0, key
        else:
            assert len(value) == n_members, key


def _batch_lever_metrics(values_list: list[dict]) -> dict:
    """The batch's lever metrics from its members' lever values, as get_score assembles them."""
    return aggregate_switching_counts(merge_member_metrics([{"levers": member_lever_metrics(v)} for v in values_list]))


def test_lever_metrics_report_logits_and_svc_setpoints():
    """Batch lever metrics summarize process-provided physical/logit quantities."""

    metrics = _batch_lever_metrics(
        [
            {
                "controllable_shunts": {
                    "feature": "logit",
                    "binary": True,
                    "value": np.asarray([-1.0, 2.0]),
                    "baseline_active": np.asarray([False, True]),
                },
                "controllable_lines": {
                    "feature": "logit",
                    "binary": True,
                    "value": np.asarray([0.0, 1.0]),
                    "baseline_active": np.asarray([True, True]),
                },
                "controllable_secondary_voltage_control_zones": {
                    "binary": False,
                    "features": {
                        "setpoint_v": np.asarray([226.0, 229.0]),
                        "delta_v": np.asarray([1.0, -1.0]),
                    },
                    "nominal_v": np.asarray([225.0, 400.0]),
                },
            },
            {
                "controllable_shunts": {
                    "feature": "logit",
                    "binary": True,
                    "value": np.asarray([0.0, 0.0]),
                    "baseline_active": np.asarray([False, True]),
                },
                "controllable_lines": {
                    "feature": "logit",
                    "binary": True,
                    "value": np.asarray([2.0, 3.0]),
                    "baseline_active": np.asarray([True, True]),
                },
                "controllable_secondary_voltage_control_zones": {
                    "binary": False,
                    "features": {
                        "setpoint_v": np.asarray([225.0, 232.0]),
                        "delta_v": np.asarray([0.0, 2.0]),
                    },
                    "nominal_v": np.asarray([225.0, 225.0]),
                },
            },
        ]
    )

    np.testing.assert_allclose(metrics["levers/controllable_shunts/logit/mean"], [0.5, 0.0])
    np.testing.assert_allclose(metrics["levers/controllable_lines/logit/min"], [0.0, 2.0])
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/setpoint_v/max"],
        [229.0, 232.0],
    )
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/delta_v/mean"],
        [0.0, 1.0],
    )
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/nominal_v_225kv/setpoint_v/mean"],
        [226.0, 228.5],
    )
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/nominal_v_225kv/delta_v/mean"],
        [1.0, 1.0],
    )
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/nominal_v_400kv/setpoint_v/max"],
        [229.0, np.nan],
    )
    np.testing.assert_allclose(
        metrics["levers/controllable_secondary_voltage_control_zones/nominal_v_400kv/delta_v/min"],
        [-1.0, np.nan],
    )
    assert "levers/controllable_shunts/n_active" not in metrics
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_active/mean"], 0.5)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_active/max"], 1.0)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_available/mean"], 2.0)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/active_ratio/mean"], 0.25)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/active_ratio/max"], 0.5)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_activated/mean"], 0.0)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_deactivated/mean"], 0.5)
    np.testing.assert_allclose(metrics["levers/controllable_shunts/n_changed/mean"], 0.5)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_active/mean"], 1.5)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_active/min"], 1.0)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_active/max"], 2.0)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_available/std"], 0.0)
    np.testing.assert_allclose(metrics["levers/controllable_lines/active_ratio/mean"], 0.75)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_activated/mean"], 0.0)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_deactivated/mean"], 0.5)
    np.testing.assert_allclose(metrics["levers/controllable_lines/n_changed/mean"], 0.5)


def test_gradient_norm_metrics_report_batch_means_only():
    """Gradient norm metrics report only mean global and per-family norms."""

    gradient = collate_graphs([
        Graph.from_dict(
            hyper_edge_set_dict={
                "controllable_shunts": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([3.0, 4.0])},
                ),
                "controllable_lines": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([0.0])},
                ),
                "controllable_secondary_voltage_control_zones": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([12.0])},
                ),
            },
            n_addresses=0,
        ),
        Graph.from_dict(
            hyper_edge_set_dict={
                "controllable_shunts": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([0.0, 0.0])},
                ),
                "controllable_lines": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([-5.0])},
                ),
                "controllable_secondary_voltage_control_zones": HyperEdgeSet.from_dict(
                    port_dict=None,
                    feature_dict={"delta": np.asarray([0.0])},
                ),
            },
            n_addresses=0,
        ),
    ])

    metrics = gradient_norm_metrics(gradient)

    assert set(metrics) == {
        "norm_l2",
        "norm_linf",
        "by_family/controllable_shunts/norm_l2",
        "by_family/controllable_lines/norm_l2",
        "by_family/controllable_secondary_voltage_control_zones/norm_l2",
    }
    np.testing.assert_allclose(metrics["norm_l2"], 9.0)
    np.testing.assert_allclose(metrics["norm_linf"], 8.5)
    np.testing.assert_allclose(metrics["by_family/controllable_shunts/norm_l2"], 2.5)
    np.testing.assert_allclose(metrics["by_family/controllable_lines/norm_l2"], 2.5)
    np.testing.assert_allclose(
        metrics["by_family/controllable_secondary_voltage_control_zones/norm_l2"],
        6.0,
    )


def test_batch_context_metrics_are_configurable():
    graph = collate_graphs([
        Graph.from_dict(
            hyper_edge_set_dict={
                "nodes": HyperEdgeSet.from_dict(port_dict=None, feature_dict={"value": np.asarray([1.0, 2.0])})
            },
            n_addresses=0,
        ),
        Graph.from_dict(
            hyper_edge_set_dict={
                "nodes": HyperEdgeSet.from_dict(port_dict=None, feature_dict={"value": np.asarray([3.0, 4.0])})
            },
            n_addresses=0,
        ),
    ])

    batch = TensioProblemBatch.__new__(TensioProblemBatch)
    batch.context = graph
    batch.context_metrics = False
    _, metrics = batch.get_context(step_with_metrics=True)
    assert metrics == {}

    batch.context_metrics = True
    _, metrics = batch.get_context(step_with_metrics=True)
    np.testing.assert_allclose(metrics["nodes/value/mean"], [1.5, 3.5])


def test_gradient_metrics_numeric_on_retreat(batch, zero_decision):
    """A retreated gradient must not leak a non-numeric leaf into the batch metrics.

    The trainer's MlflowTracker.run_append calls np.isnan / np.nanmean on every flattened metric leaf, so a
    string leaf crashes the whole run at a log step (the real-data 'ufunc isnan not supported' TypeError).
    A retreat records its caught exception as an 'error' MESSAGE string. Force a retreat deterministically
    with a NaN decision that pypowsybl rejects at secondary voltage control injection, and assert every returned metric leaf is
    np.isnan-safe — i.e. numeric_metrics dropped the string but kept the numeric 'retreat' flag.
    """
    import copy

    import flatdict

    nan_decision = copy.deepcopy(zero_decision)
    for hes in nan_decision.hyper_edge_sets.values():
        if hes.feature_array is not None:
            arr = np.asarray(hes.feature_array, dtype=float).copy()
            arr[:] = np.nan
            hes.feature_array = arr

    _, metrics = batch.get_gradient(decision=nan_decision, step_with_metrics=True)

    flat = flatdict.FlatDict(metrics, delimiter="/")
    for k, v in flat.items():
        np.isnan(np.asarray(v, dtype=float))  # mimics MlflowTracker.run_append; must not raise
    # The retreat fired and its numeric flag survived (the string 'error' leaf was dropped, not the run).
    assert any("retreat" in k for k in flat), f"expected a retreat flag in metrics, got {list(flat)}"


def test_partial_batch_fewer_instances_than_envs(ray_session):
    """A final batch smaller than the actor pool must only touch the initialised actors. Regression for
    the eval-path AttributeError: 'NoneType' object has no attribute 'current_shape' — get_context on an
    uninitialised tail actor returns None and broke collation."""
    n_instances = 1
    envs = [TensioProblemRay.remote() for _ in range(n_instances + 1)]  # one extra, deliberately uninitialised
    sources = [FileSource(_NETWORK_PATH, _LINES_PATH, _SHUNTS_PATH, _SECONDARY_VOLTAGE_CONTROL_PATH, _CFG)
               for _ in range(n_instances)]

    batch = TensioProblemBatch.create(envs, sources)

    assert len(batch.envs) == n_instances  # the batch keeps only the initialised actors
    ctx, _ = batch.get_context()
    assert ctx is not None
    scores, _ = batch.get_score(decision=batch.get_zero_decision()[0])
    assert len(scores) == n_instances


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


class TestCreate:
    def test_returns_tensio_problem_batch(self, batch):
        assert isinstance(batch, TensioProblemBatch)

    def test_has_batch_size_envs(self, batch):
        assert len(batch.envs) == BATCH_SIZE

    def test_context_is_jax_graph(self, batch):
        assert isinstance(batch.context, Graph)

    def test_context_is_batched(self, batch):
        assert batch.context.is_batch

    def test_zero_decision_is_jax_graph(self, batch):
        assert isinstance(batch.zero_decision, Graph)

    def test_zero_decision_is_batched(self, batch):
        assert batch.zero_decision.is_batch


# ---------------------------------------------------------------------------
# get_context
# ---------------------------------------------------------------------------


class TestGetContext:
    def test_returns_batched_jax_graph(self, batch):
        ctx, _ = batch.get_context()
        assert isinstance(ctx, Graph)
        assert ctx.is_batch

    def test_without_metrics_returns_empty_dict(self, batch):
        _, metrics = batch.get_context(step_with_metrics=False)
        assert metrics == {}

    def test_with_metrics_returns_nonempty_dict(self, batch):
        _, metrics = batch.get_context(step_with_metrics=True)
        assert len(metrics) > 0

    def test_step_parameter_is_accepted(self, batch):
        ctx, _ = batch.get_context(step=0)
        assert isinstance(ctx, Graph)


# ---------------------------------------------------------------------------
# get_zero_decision
# ---------------------------------------------------------------------------


class TestGetZeroDecision:
    def test_returns_batched_jax_graph(self, batch):
        zd, _ = batch.get_zero_decision()
        assert isinstance(zd, Graph)
        assert zd.is_batch

    def test_without_metrics_returns_empty_dict(self, batch):
        _, metrics = batch.get_zero_decision(step_with_metrics=False)
        assert metrics == {}

    def test_with_metrics_returns_nonempty_dict(self, batch):
        _, metrics = batch.get_zero_decision(step_with_metrics=True)
        assert len(metrics) > 0


# ---------------------------------------------------------------------------
# get_score
# ---------------------------------------------------------------------------


class TestGetScore:
    def test_returns_list_of_floats(self, batch, zero_decision):
        scores, _ = batch.get_score(decision=zero_decision)
        assert isinstance(scores, list)
        assert len(scores) == BATCH_SIZE
        assert all(isinstance(s, float) for s in scores)

    def test_returns_dict(self, batch, zero_decision):
        _, metrics = batch.get_score(decision=zero_decision)
        assert isinstance(metrics, dict)

    def test_scores_are_non_negative(self, batch, zero_decision):
        scores, _ = batch.get_score(decision=zero_decision)
        assert all(s >= 0.0 for s in scores)

    def test_batch_scores_match_individual_scores(self, batch, zero_decision):
        """Each problem in the batch uses the same network, so all scores must be equal."""
        scores, _ = batch.get_score(decision=zero_decision)
        assert all(pytest.approx(scores[0]) == s for s in scores[1:])

    def test_step_parameter_is_accepted(self, batch, zero_decision):
        scores, _ = batch.get_score(decision=zero_decision, step=0)
        assert len(scores) == BATCH_SIZE

    def test_with_metrics_produces_per_instance_lists(self, batch, zero_decision):
        _, metrics = batch.get_score(decision=zero_decision, step_with_metrics=True)
        _assert_per_member_lists(metrics, BATCH_SIZE)


# ---------------------------------------------------------------------------
# get_gradient
# ---------------------------------------------------------------------------


class TestGetGradient:
    def test_returns_batched_jax_graph(self, batch, zero_decision):
        gradient, _ = batch.get_gradient(decision=zero_decision)
        assert isinstance(gradient, Graph)
        assert gradient.is_batch

    def test_gradient_shape_matches_decision(self, batch, zero_decision):
        gradient, _ = batch.get_gradient(decision=zero_decision)
        for key in zero_decision.hyper_edge_sets:
            assert gradient.hyper_edge_sets[key].feature_array.shape == (
                zero_decision.hyper_edge_sets[key].feature_array.shape
            )

    def test_returns_dict(self, batch, zero_decision):
        _, metrics = batch.get_gradient(decision=zero_decision)
        assert isinstance(metrics, dict)

    def test_with_metrics_includes_score_metrics(self, batch, zero_decision):
        _, metrics = batch.get_gradient(decision=zero_decision, step_with_metrics=True)
        assert "compute_score/score" in metrics
        assert "compute_score/n_lf_iterations" in metrics
        assert "norm_l2" in metrics
        assert "norm_linf" in metrics
        assert len(metrics["compute_score/score"]) == BATCH_SIZE
        assert len(metrics["compute_score/n_lf_iterations"]) == BATCH_SIZE

    def test_step_parameter_is_accepted(self, batch, zero_decision):
        gradient, _ = batch.get_gradient(decision=zero_decision, step=0)
        assert isinstance(gradient, Graph)


# ---------------------------------------------------------------------------
# context_structure / decision_structure
# ---------------------------------------------------------------------------


class TestStructureProperties:
    def test_context_structure_is_graph_structure(self, batch):
        assert isinstance(batch.context_structure, GraphStructure)

    def test_decision_structure_is_graph_structure(self, batch):
        assert isinstance(batch.decision_structure, GraphStructure)

    def test_context_structure_is_module_level_constant(self, batch):
        assert batch.context_structure is TensioInputStructure

    def test_decision_structure_is_module_level_constant(self, batch):
        assert batch.decision_structure is TensioOutputStructure


# ---------------------------------------------------------------------------
# Heterogeneous-network batch
# Three variants of the IEEE-118 network with *different* numbers of
# controllable objects, so context/decision shapes differ across instances.
# This exercises the shape-normalisation and padding code paths in
# create.
# ---------------------------------------------------------------------------

N_VARIANTS = 3  # must match the number of tuples in ieee118_variant_data


@pytest.fixture(scope="module")
def batch_mixed(ray_session, ieee118_variant_data) -> TensioProblemBatch:
    """TensioProblemBatch built from three different IEEE-118 variants."""
    envs = [TensioProblemRay.remote() for _ in range(N_VARIANTS)]
    return TensioProblemBatch.create(envs, [FileSource(*data) for data in ieee118_variant_data])


@pytest.fixture(scope="module")
def zero_decision_mixed(batch_mixed: TensioProblemBatch) -> Graph:
    zd, _ = batch_mixed.get_zero_decision()
    return zd


class TestCreateMixed:
    def test_returns_tensio_problem_batch(self, batch_mixed):
        assert isinstance(batch_mixed, TensioProblemBatch)

    def test_has_n_variants_envs(self, batch_mixed):
        assert len(batch_mixed.envs) == N_VARIANTS

    def test_context_is_batched_jax_graph(self, batch_mixed):
        assert isinstance(batch_mixed.context, Graph)
        assert batch_mixed.context.is_batch

    def test_zero_decision_is_batched_jax_graph(self, batch_mixed):
        assert isinstance(batch_mixed.zero_decision, Graph)
        assert batch_mixed.zero_decision.is_batch

    def test_context_padded_to_largest_controllable_shunts(self, batch_mixed):
        """Context must be padded to the largest variant (13 shunts from variant 0)."""
        assert batch_mixed.context.hyper_edge_sets["controllable_shunts"].n_obj == 13

    def test_context_padded_to_largest_controllable_lines(self, batch_mixed):
        """Context must be padded to the largest variant (4 lines from variants 0 and 1)."""
        assert batch_mixed.context.hyper_edge_sets["controllable_lines"].n_obj == 4

    def test_zero_decision_padded_to_largest_controllable_shunts(self, batch_mixed):
        assert batch_mixed.zero_decision.hyper_edge_sets["controllable_shunts"].n_obj == 13

    def test_zero_decision_padded_to_largest_controllable_lines(self, batch_mixed):
        assert batch_mixed.zero_decision.hyper_edge_sets["controllable_lines"].n_obj == 4


class TestCreateFailures:
    def test_every_member_failing_raises_with_the_reasons(self, monkeypatch, caplog):
        monkeypatch.setattr(
            "tensio.training.batch.ray.get",
            lambda refs: [
                InitResult(False, "case-a", "ConnectionError", "feature store unreachable"),
                InitResult(False, "case-b", "TimeoutError", "request timed out"),
            ],
        )
        fs_cfg = {"_target_": "fake.FeatureStoreClient"}
        sources = [FeatureStoreSource({"name": n, "config_id": "cfg", "code_version": 1, "storage_path": f"{n}.zip"},
                                      fs_cfg) for n in ("case-a", "case-b")]
        with caplog.at_level("WARNING", logger="tensio"), pytest.raises(BatchInitError) as error:
            TensioProblemBatch.create([_FakeEnv(), _FakeEnv()], sources)
        assert "2/2 batch member(s) failed to load" in caplog.text
        assert "ConnectionError=1" in str(error.value) and "TimeoutError=1" in str(error.value)

    def test_a_failing_member_is_dropped_and_named(self, ray_session):
        """A source that cannot load drops its member; the others make the batch, in order."""
        # num_cpus=0: the module's fixtures keep their actors, and every CPU of the session, for the module
        envs = [TensioProblemRay.options(num_cpus=0).remote() for _ in range(2)]
        sources = [FileSource(_NETWORK_PATH, _LINES_PATH, _SHUNTS_PATH, _SECONDARY_VOLTAGE_CONTROL_PATH, _CFG, name="good"),
                   FileSource("/does/not/exist.xiidm", _LINES_PATH, _SHUNTS_PATH, _SECONDARY_VOLTAGE_CONTROL_PATH, _CFG,
                              name="missing")]
        try:
            batch = TensioProblemBatch.create(envs, sources)
            assert batch.names == ["good"]
            assert [f.name for f in batch.failures] == ["missing"]
            assert len(batch.envs) == 1
        finally:
            for env in envs:
                ray.kill(env)


class TestGetScoreMixed:
    def test_returns_n_variants_scores(self, batch_mixed, zero_decision_mixed):
        scores, _ = batch_mixed.get_score(decision=zero_decision_mixed)
        assert len(scores) == N_VARIANTS

    def test_all_scores_are_non_negative(self, batch_mixed, zero_decision_mixed):
        scores, _ = batch_mixed.get_score(decision=zero_decision_mixed)
        assert all(s >= 0.0 for s in scores)

    def test_scores_are_floats(self, batch_mixed, zero_decision_mixed):
        scores, _ = batch_mixed.get_score(decision=zero_decision_mixed)
        assert all(isinstance(s, float) for s in scores)

    def test_scores_differ_across_variants(self, batch_mixed, zero_decision_mixed):
        """Different networks must produce at least two distinct scores."""
        scores, _ = batch_mixed.get_score(decision=zero_decision_mixed)
        assert len({round(s, 6) for s in scores}) > 1

    def test_with_metrics_produces_per_instance_lists(self, batch_mixed, zero_decision_mixed):
        _, metrics = batch_mixed.get_score(decision=zero_decision_mixed, step_with_metrics=True)
        _assert_per_member_lists(metrics, N_VARIANTS)

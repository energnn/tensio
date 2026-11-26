# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import os

import jax.numpy as jnp
import pytest
from energnn.graph import Graph, GraphStructure
from omegaconf import DictConfig

from tensio.graphs import TensioInputStructure, TensioOutputStructure, build_zero_decision
from tensio.problem import TensioProblem

_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "objective_function": {
            "epsilon_i": 0.05,
            "epsilon_v": 0.05,
            "lambda_i": 1.0,
            "lambda_v": 1.0,
            "lambda_j": 0.01,
        },
    }
)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")

_DECISION_HYPER_EDGE_SETS = frozenset(
    {"controllable_shunts", "controllable_lines", "controllable_secondary_voltage_control_zones"}
)


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    return TensioProblem.create(
        network_path=_NETWORK_PATH,
        lines_path=_LINES_PATH,
        shunts_path=_SHUNTS_PATH,
        secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH,
        cfg=_CFG,
        context_metrics=True,
    )


@pytest.fixture(scope="module")
def zero_decision(problem: TensioProblem) -> Graph:
    zd, _ = problem.get_zero_decision()
    return zd


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


class TestCreate:
    def test_returns_tensio_problem_instance(self, problem):
        assert isinstance(problem, TensioProblem)

    def test_context_is_not_none(self, problem):
        assert problem.context is not None

    def test_zero_decision_is_not_none(self, problem):
        assert problem.zero_decision is not None

    def test_context_is_graph(self, problem):
        assert isinstance(problem.context, Graph)

    def test_zero_decision_is_graph(self, problem):
        assert isinstance(problem.zero_decision, Graph)


# ---------------------------------------------------------------------------
# set_metadata / get_metadata
# ---------------------------------------------------------------------------


class TestMetadata:
    def test_get_metadata_before_set_metadata_raises(self, problem):
        fresh = TensioProblem(process=problem.process, context=problem.context, zero_decision=problem.zero_decision)
        with pytest.raises(ValueError):
            fresh.get_metadata()

    def test_get_metadata_returns_what_set_metadata_attached(self, problem):
        fresh = TensioProblem(process=problem.process, context=problem.context, zero_decision=problem.zero_decision)
        fresh.set_metadata(name="instance", config_id="build", filter_tags={"split": "train"})
        metadata = fresh.get_metadata()
        assert metadata["name"] == "instance"
        assert metadata["config_id"] == "build"
        assert metadata["filter_tags"] == {"split": "train"}
        assert metadata["code_version"] == TensioProblem.get_code_version()
        assert metadata["decision_shape"] == problem.zero_decision.true_shape.to_jsonable_dict()


# ---------------------------------------------------------------------------
# build_zero_decision
# ---------------------------------------------------------------------------


class TestBuildZeroDecision:
    def test_returns_graph(self, problem):
        zd = build_zero_decision(problem.context)
        assert isinstance(zd, Graph)

    def test_has_decision_hyper_edge_sets(self, problem):
        zd = build_zero_decision(problem.context)
        assert _DECISION_HYPER_EDGE_SETS.issubset(zd.hyper_edge_sets.keys())

    def test_all_features_are_zero(self, problem):
        zd = build_zero_decision(problem.context)
        for he in zd.hyper_edge_sets.values():
            assert jnp.all(he.feature_array == 0.0)

    def test_object_counts_match_context(self, problem):
        zd = build_zero_decision(problem.context)
        for edge_name in _DECISION_HYPER_EDGE_SETS:
            assert zd.hyper_edge_sets[edge_name].n_obj == problem.context.hyper_edge_sets[edge_name].n_obj


# ---------------------------------------------------------------------------
# context_structure / decision_structure
# ---------------------------------------------------------------------------


class TestStructureProperties:
    def test_context_structure_is_graph_structure(self, problem):
        assert isinstance(problem.context_structure, GraphStructure)

    def test_decision_structure_is_graph_structure(self, problem):
        assert isinstance(problem.decision_structure, GraphStructure)

    def test_context_structure_is_module_level_constant(self, problem):
        assert problem.context_structure is TensioInputStructure

    def test_decision_structure_is_module_level_constant(self, problem):
        assert problem.decision_structure is TensioOutputStructure

    def test_decision_structure_has_controllable_hyper_edge_sets(self, problem):
        assert _DECISION_HYPER_EDGE_SETS.issubset(problem.decision_structure.hyper_edge_sets.keys())


# ---------------------------------------------------------------------------
# get_context
# ---------------------------------------------------------------------------


class TestGetContext:
    def test_returns_graph(self, problem):
        ctx, _ = problem.get_context()
        assert isinstance(ctx, Graph)

    def test_without_info_returns_empty_dict(self, problem):
        _, info = problem.get_context(step_with_metrics=False)
        assert info == {}

    def test_with_info_returns_nonempty_dict(self, problem):
        _, info = problem.get_context(step_with_metrics=True)
        assert len(info) > 0

    def test_step_parameter_is_accepted(self, problem):
        ctx, _ = problem.get_context(step=42)
        assert isinstance(ctx, Graph)

    def test_returns_same_graph_as_attribute(self, problem):
        ctx, _ = problem.get_context()
        assert ctx is problem.context


# ---------------------------------------------------------------------------
# get_zero_decision
# ---------------------------------------------------------------------------


class TestGetZeroDecision:
    def test_returns_graph(self, problem):
        zd, _ = problem.get_zero_decision()
        assert isinstance(zd, Graph)

    def test_without_info_returns_empty_dict(self, problem):
        _, info = problem.get_zero_decision(step_with_metrics=False)
        assert info == {}

    def test_with_info_returns_nonempty_dict(self, problem):
        _, info = problem.get_zero_decision(step_with_metrics=True)
        assert len(info) > 0

    def test_has_decision_hyper_edge_sets(self, problem):
        zd, _ = problem.get_zero_decision()
        assert _DECISION_HYPER_EDGE_SETS.issubset(zd.hyper_edge_sets.keys())

    def test_features_are_all_zero(self, problem, zero_decision):
        for he in zero_decision.hyper_edge_sets.values():
            assert jnp.all(he.feature_array == 0.0)

    def test_step_parameter_is_accepted(self, problem):
        zd, _ = problem.get_zero_decision(step=0)
        assert isinstance(zd, Graph)


# ---------------------------------------------------------------------------
# get_score
# ---------------------------------------------------------------------------


class TestGetScore:
    def test_returns_float(self, problem, zero_decision):
        score, _ = problem.get_score(decision=zero_decision)
        assert isinstance(score, float)

    def test_returns_dict(self, problem, zero_decision):
        _, info = problem.get_score(decision=zero_decision)
        assert isinstance(info, dict)

    def test_score_is_non_negative(self, problem, zero_decision):
        score, _ = problem.get_score(decision=zero_decision)
        assert score >= 0.0

    def test_without_info_compute_score_has_load_flow_status(self, problem, zero_decision):
        # The light (step_with_metrics=False) path still surfaces LF status so callers can
        # detect/reject a diverged step and inspect Newton-Raphson iterations.
        _, info = problem.get_score(decision=zero_decision, step_with_metrics=False)
        assert set(info["compute_score"].keys()) == {"converged", "n_lf_iterations"}

    def test_with_info_has_expected_keys(self, problem, zero_decision):
        _, info = problem.get_score(decision=zero_decision, step_with_metrics=True)
        expected = {
            "converged",
            "line_overflow_score",
            "twt_overflow_score",
            "bus_voltage_score",
            "line_joule_score",
            "twt_joule_score",
            "score",
            "n_lf_iterations",
        }
        assert expected.issubset(info["compute_score"].keys())

    def test_with_info_score_matches_returned_value(self, problem, zero_decision):
        score, info = problem.get_score(decision=zero_decision, step_with_metrics=True)
        assert info["compute_score"]["score"] == pytest.approx(score)

    def test_with_info_individual_terms_are_non_negative(self, problem, zero_decision):
        _, info = problem.get_score(decision=zero_decision, step_with_metrics=True)
        for key in ("line_overflow_score", "twt_overflow_score", "bus_voltage_score", "line_joule_score", "twt_joule_score"):
            assert info["compute_score"][key] >= 0.0, f"{key} must be non-negative"

    def test_step_parameter_is_accepted(self, problem, zero_decision):
        score, _ = problem.get_score(decision=zero_decision, step=0)
        assert isinstance(score, float)


# ---------------------------------------------------------------------------
# get_gradient
# ---------------------------------------------------------------------------


class TestGetGradient:
    def test_returns_graph(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision)
        assert isinstance(gradient, Graph)

    def test_gradient_has_decision_hyper_edge_sets(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision)
        assert _DECISION_HYPER_EDGE_SETS.issubset(gradient.hyper_edge_sets.keys())

    def test_gradient_has_the_shape_of_the_decision(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision)
        for key, decision_set in zero_decision.hyper_edge_sets.items():
            assert gradient.hyper_edge_sets[key].feature_array.shape == decision_set.feature_array.shape, key

    def test_step_parameter_is_accepted(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision, step=0)
        assert isinstance(gradient, Graph)


# save / load are exercised end-to-end in tests/test_problem_save_load.py.

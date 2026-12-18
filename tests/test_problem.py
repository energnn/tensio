# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import copy
import dataclasses
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
from energnn.graph import Graph, GraphStructure
from omegaconf import DictConfig

from tensio.graphs import TensioInputStructure, TensioOutputStructure, build_zero_decision
from tensio.problem import TensioProblem
from tensio.process import LeverParameters, LeverSelection, Loss, LossParameters, LossSelection
from tests.from_files import descriptions, problem_from_files

_CFG = DictConfig({
    "levers": {"parameters": {
        "shunts": {"init_factor": 1.0, "delta_factor": 1.0},
        "lines": {"init_factor": 1.0, "delta_factor": 1.0},
        "zones": {"init_factor": 1.0, "delta_factor": 0.01},
    }},
    "loss": {
        "selection": {"min_nominal_v": 200.0},
        "parameters": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    },
})

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")

_DECISION_HYPER_EDGE_SETS = frozenset(
    {"controllable_shunts", "controllable_lines", "controllable_secondary_voltage_control_zones",
     "controllable_generators"}
)


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    problem = problem_from_files(
        network_path=_NETWORK_PATH,
        lines_path=_LINES_PATH,
        shunts_path=_SHUNTS_PATH,
        secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH,
        cfg=_CFG,
    )
    problem.context_metrics = True  # so get_context(step_with_metrics=True) returns the context statistics
    return problem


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

    def test_context_is_jax_graph(self, problem):
        assert isinstance(problem.context, Graph)

    def test_zero_decision_is_jax_graph(self, problem):
        assert isinstance(problem.zero_decision, Graph)


# ---------------------------------------------------------------------------
# build_zero_decision
# ---------------------------------------------------------------------------


class TestBuildZeroDecision:
    def test_returns_jax_graph(self, problem):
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
    def test_returns_jax_graph(self, problem):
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
    def test_returns_jax_graph(self, problem):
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
# NotImplementedError surfaces
# ---------------------------------------------------------------------------


class TestGetGradient:
    def test_returns_jax_graph(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision)
        assert isinstance(gradient, Graph)

    def test_gradient_has_decision_hyper_edge_sets(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision)
        assert _DECISION_HYPER_EDGE_SETS.issubset(gradient.hyper_edge_sets.keys())

    def test_step_parameter_is_accepted(self, problem, zero_decision):
        gradient, _ = problem.get_gradient(decision=zero_decision, step=0)
        assert isinstance(gradient, Graph)


# save / load are exercised end-to-end in tests/test_problem_save_load.py.


# ---------------------------------------------------------------------------
# TensioProblem(network): everything but the network is optional
# ---------------------------------------------------------------------------


def _n_levers(problem: TensioProblem) -> dict[str, int]:
    return {family.name: len(family.df) for family in problem.process.families}


def _csv_descriptions() -> dict:
    """The four descriptions of the ``problem`` fixture: its CSV tables and its config."""
    return descriptions(_CFG, shunts_path=_SHUNTS_PATH, lines_path=_LINES_PATH,
                        secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH)


def _assert_score_and_gradient(problem: TensioProblem) -> None:
    decision, _ = problem.get_zero_decision()
    score, _ = problem.get_score(decision=decision)
    assert np.isfinite(score)
    gradient, info = problem.get_gradient(decision=decision, step_with_metrics=True)
    assert not info["compute_gradient"].get("retreat"), info
    for key in _DECISION_HYPER_EDGE_SETS:
        assert gradient.hyper_edge_sets[key].feature_array.shape == decision.hyper_edge_sets[key].feature_array.shape


def test_create_from_network_only():
    """A bare network: every linear shunt, the zones the network carries and the voltage-regulating
    generators no zone drives are levers; the lines are not (hidden while their gradient is incomplete)."""
    network = pn.load(_NETWORK_PATH)
    n_zones = len(network.get_extensions("secondaryVoltageControl", "zones"))
    assert n_zones > 0
    regulating = network.get_generators(attributes=["voltage_regulator_on"])["voltage_regulator_on"]
    units = network.get_extensions("secondaryVoltageControl", "units")
    n_generators = int((regulating & ~regulating.index.isin(units.index[units["participate"]])).sum())
    assert 0 < n_generators < int(regulating.sum())

    problem = TensioProblem(network)

    assert _n_levers(problem) == {
        "shunts": len(network.get_shunt_compensators()),
        "lines": 0,
        "zones": n_zones,
        "generators": n_generators,
    }
    _assert_score_and_gradient(problem)


def test_create_with_id_lists_and_partial_parameters():
    """Levers picked by id, and parameters giving a few values: the rest takes the defaults."""
    lines = pd.read_csv(_LINES_PATH, sep=";")["line_id"].tolist()
    shunts = pd.read_csv(_SHUNTS_PATH, sep=";")["shunt_id"].tolist()
    problem = TensioProblem(
        pn.load(_NETWORK_PATH),
        lever_selection=LeverSelection(shunts, lines, ["ZONE_HT"], ["B10-G", "B12-G", "B1-G"]),
        lever_parameters=LeverParameters(lines={"delta_factor": 0.5}, shunts={"beta": 2.0}, zones={"beta": 3.0},
                                         generators={"delta_factor": 0.1, "beta": 4.0}),
        loss_parameters=LossParameters(lambda_j=0.01),
    )
    assert problem.process.controllable_lines.parameters.delta_factor == 0.5
    assert problem.process.controllable_lines.parameters.max_logit == 3.0  # a default, beside the given value
    assert problem.process.controllable_shunts.parameters.beta == 2.0
    assert problem.process.controllable_secondary_voltage_control_zones.parameters.beta == 3.0
    assert list(problem.process.controllable_shunts.df.index) == shunts
    assert set(problem.process.controllable_lines.df.index) <= set(lines)
    assert list(problem.process.controllable_secondary_voltage_control_zones.df.index) == ["ZONE_HT"]
    # B1-G participates in ZONE_HT, which sets its setpoint: it is not a lever of its own.
    assert list(problem.process.controllable_generators.df.index) == ["B10-G", "B12-G"]
    assert problem.process.controllable_generators.parameters.delta_factor == 0.1
    assert problem.process.controllable_generators.parameters.beta == 4.0
    assert problem.process.loss.parameters.lambda_j == 0.01
    assert problem.process.levers.parameters.generators == problem.process.controllable_generators.parameters
    _assert_score_and_gradient(problem)


def test_lever_selection_from_csv(tmp_path):
    """A path gives its family's table, a path left out the family's default."""
    path = tmp_path / "shunts.csv"
    path.write_text("shunt_id;region\nB34-C;R1\nB37-S;R1\n")
    selection = LeverSelection.from_csv(shunts_path=str(path))
    assert list(selection.shunts["shunt_id"]) == ["B34-C", "B37-S"]
    assert selection.lines is False and selection.zones is True and selection.generators is True


def test_create_without_any_lever():
    """Every family switched off: a problem that still scores, with an empty decision."""
    problem = TensioProblem(
        pn.load(_NETWORK_PATH),
        lever_selection=LeverSelection(shunts=False, lines=False, zones=False, generators=False),
    )
    assert _n_levers(problem) == {"shunts": 0, "lines": 0, "zones": 0, "generators": 0}
    decision, _ = problem.get_zero_decision()
    assert np.isfinite(problem.get_score(decision=decision)[0])


def test_zero_decision_survives_an_in_place_descent():
    """A descent updates its decision in place: the problem's zero decision must stay zero, and injecting it
    again must give back the initial score."""
    problem = TensioProblem(pn.create_ieee14())
    decision, _ = problem.get_zero_decision()
    initial, _ = problem.get_score(decision=decision)
    for _ in range(3):
        gradient, _ = problem.get_gradient(decision=decision)
        decision.feature_flat_array -= gradient.feature_flat_array
    assert problem.get_score(decision=decision)[0] != pytest.approx(initial)

    zero, _ = problem.get_zero_decision()
    assert not np.asarray(zero.feature_flat_array).any()
    # To the load flow's convergence tolerance only: this solve starts warm from the descent's last state, the
    # initial one started cold, and the two stop a little apart (1.6e-4 here, 6e-10 with a 1e-6 tolerance).
    assert problem.get_score(decision=zero)[0] == pytest.approx(initial, rel=1e-3)


def _line_gradient(problem: TensioProblem, line_id: str, delta: float) -> float:
    """The gradient of *line_id*'s lever, its delta set to *delta* on the zero decision."""
    lines = problem.process.controllable_lines
    i = lines.df.index.get_loc(line_id)
    decision, _ = problem.get_zero_decision()
    values = np.asarray(decision.hyper_edge_sets[lines.key].feature_array).copy()
    values[i, 0] = delta
    decision.hyper_edge_sets[lines.key].feature_array = values
    gradient, info = problem.get_gradient(decision=decision, step_with_metrics=True)
    assert not info["compute_gradient"].get("retreat"), info
    return float(np.asarray(gradient.hyper_edge_sets[lines.key].feature_array)[i, 0])


def test_binary_logit_stops_at_its_bound():
    """An on/off lever's logit stops at ±max_logit: the gradient there is the sigmoid's at the bound, not the
    faded one further out, and it is zeroed only where a step would push the logit further out."""
    from tensio.process.objective.levers.relaxation import decision_space_gradient

    slope = lambda z: np.exp(-z) / (1.0 + np.exp(-z)) ** 2  # noqa: E731 - sigmoid'(z)
    spec = dict(binary=True, z0=np.ones(3), factor=1.0, scale=np.ones(3), beta=1.0, max_logit=np.full(3, 3.0))
    gradient = decision_space_gradient(spec, np.array([0.0, 2.0, 50.0]), np.ones(3), None)
    np.testing.assert_allclose(gradient, [slope(1.0), slope(3.0), slope(3.0)], rtol=1e-6)

    problem = TensioProblem(pn.load(_NETWORK_PATH),
                                   lever_parameters=LeverParameters(shunts={"max_logit": 2.0}))
    shunts = problem.process.controllable_shunts
    assert shunts.parameters.max_logit == 2.0
    decision, _ = problem.get_zero_decision()
    far = copy.deepcopy(decision.hyper_edge_sets[shunts.key])
    far.feature_array = np.full_like(np.asarray(far.feature_array), 10.0)
    np.testing.assert_array_equal(shunts.activation_logit(far), 2.0)
    ones = np.ones(len(shunts.df))
    np.testing.assert_array_equal(shunts.project_gradient(far, ones), ones)  # a step back inside is kept
    np.testing.assert_array_equal(shunts.project_gradient(far, -ones), 0.0)  # a step further out is not
    # A bound below the zero decision's own logit widens to it: the zero decision is reproduced as is.
    shunts.parameters = dataclasses.replace(shunts.parameters, max_logit=0.5)
    np.testing.assert_array_equal(shunts.activation_logit(decision.hyper_edge_sets[shunts.key]),
                                  shunts.baseline_logit())


def test_descent_with_a_large_step_does_not_flip_the_shunt_back_and_forth():
    """IEEE-14's one shunt pays to stay on. A large step used to throw it across the switch and back at every
    other step (the removed prior pulled the logit to 0, the switch itself); it now stays on, within the bound."""
    problem = TensioProblem(pn.create_ieee14(), loss_parameters=LossParameters(lambda_j=1e-2))
    shunts = problem.process.controllable_shunts
    decision, _ = problem.get_zero_decision()
    for _ in range(40):
        gradient, _ = problem.get_gradient(decision=decision)
        decision.feature_flat_array -= 100.0 * gradient.feature_flat_array
        logit = shunts.activation_logit(decision.hyper_edge_sets[shunts.key])
        assert (logit > 0.0).all() and (logit <= shunts.parameters.max_logit).all()


def test_look_ahead_holds_back_a_switch_that_does_not_pay():
    """Opening L4-5-1 raises the score, though its local slope says it lowers it: one step from the switch,
    the plain gradient pushes the line across, the look-ahead one pushes it back. Away from any switch the
    look-ahead changes nothing. The Joule losses weigh 1 here: they are what opening the line costs."""
    line, near, selection = "L4-5-1", -0.99, LeverSelection(shunts=False, lines=True, generators=False)
    loss_parameters = LossParameters(lambda_j=1.0)
    plain = TensioProblem(pn.load(_NETWORK_PATH), lever_selection=selection, loss_parameters=loss_parameters,
                                 lever_parameters=LeverParameters(lines={"lookahead": 0.0}))
    ahead = TensioProblem(pn.load(_NETWORK_PATH), lever_selection=selection,
                                 loss_parameters=loss_parameters)  # the look-ahead is on by default
    assert plain.process.controllable_lines.parameters.lookahead == 0.0
    assert ahead.process.controllable_lines.parameters.lookahead == 1.0

    lines = plain.process.controllable_lines
    zero, _ = plain.get_zero_decision()
    opened = copy.deepcopy(zero)
    values = np.asarray(opened.hyper_edge_sets[lines.key].feature_array).copy()
    values[lines.df.index.get_loc(line), 0] = -2.0
    opened.hyper_edge_sets[lines.key].feature_array = values
    assert plain.get_score(decision=opened)[0] > plain.get_score(decision=zero)[0] + 1.0

    assert _line_gradient(plain, line, near) > 0.0  # a descent step lowers the logit: the line opens
    assert _line_gradient(ahead, line, near) < 0.0  # the trial state scored worse: back from the switch

    far_plain, _ = plain.get_gradient(decision=zero)
    far_ahead, _ = ahead.get_gradient(decision=zero)
    np.testing.assert_allclose(far_ahead.feature_flat_array, far_plain.feature_flat_array, rtol=1e-9)

    # The trial left the network at another decision: scoring the current one still gives its own score.
    ahead.get_gradient(decision=opened)
    assert ahead.get_score(decision=zero)[0] == pytest.approx(plain.get_score(decision=zero)[0], rel=1e-9)


def test_create_on_network_without_secondary_voltage_control():
    """A network carrying no secondary voltage control extension gets no zone lever."""
    problem = TensioProblem(pn.create_ieee14())
    assert _n_levers(problem)["zones"] == 0
    _assert_score_and_gradient(problem)


def test_generator_setpoint_gradient_matches_finite_difference():
    """d(score)/d(target_v) of the generators vs central differences of the real score, on a network without
    secondary voltage control and without distributed slack error to speak of (lambda_j=0: the voltage and
    current terms only), for the generators that weigh on the score."""
    network = pn.load(_NETWORK_PATH.replace("ieee118.xiidm", "ieee118_violated.xiidm"))
    network.remove_extensions("secondaryVoltageControl", network.id)
    problem = TensioProblem(network, lever_selection=LeverSelection(False, False, False),
                                   loss_parameters=LossParameters(lambda_j=0.0))
    key, zero = "controllable_generators", problem.get_zero_decision()[0]
    gradient, info = problem.get_gradient(decision=zero, step_with_metrics=True)
    assert not info["compute_gradient"].get("retreat"), info
    gradient = np.asarray(gradient.hyper_edge_sets[key].feature_array)[:, 0]

    strongest = np.argsort(-np.abs(gradient))[:5]
    for i in strongest:
        scores = []
        for sign in (1, -1):
            decision = copy.deepcopy(zero)
            delta = np.zeros_like(np.asarray(decision.hyper_edge_sets[key].feature_array))
            delta[i, 0] = sign * 0.05
            decision.hyper_edge_sets[key].feature_array = delta
            scores.append(problem.get_score(decision=decision)[0])
        assert gradient[i] == pytest.approx((scores[0] - scores[1]) / 0.1, rel=0.02)


# ---------------------------------------------------------------------------
# loss: the cost function given at creation
# ---------------------------------------------------------------------------


def test_default_objective_optimises_every_element():
    """No objective given: every connected line and transformer and every bus of the network is optimised."""
    network = pn.load(_NETWORK_PATH)
    objective = TensioProblem(network).process.loss

    def connected(table: pd.DataFrame) -> pd.Index:
        return table.index[table["connected1"] & table["connected2"] & ~table["fictitious"]]

    attributes = ["connected1", "connected2", "fictitious"]
    assert set(objective.lines_to_optimize.index) == set(connected(network.get_lines(attributes=attributes)))
    assert set(objective.twt_to_optimize.index) == set(
        connected(network.get_2_windings_transformers(attributes=attributes)))
    assert set(objective.bus_to_optimize.index) == set(network.get_buses(attributes=[]).index)


def test_loss_given_at_creation():
    """The parameters and id lists given at creation reach the problem's loss."""
    network = pn.load(_NETWORK_PATH)
    lines = network.get_lines(attributes=[]).index[:3].to_list()
    selection = LossSelection(lines_to_optimize=lines, twt_to_optimize=[])
    parameters = LossParameters(lambda_j=0.01, epsilon_v=0.1)

    problem = TensioProblem(network, loss_selection=selection, loss_parameters=parameters)

    built = problem.process.loss
    assert isinstance(built, Loss) and selection.lines_to_optimize == lines  # the description is left as given
    assert list(built.lines_to_optimize.index) == lines
    assert list(built.lines_to_optimize.columns) == ["permanent_limit_1", "permanent_limit_2"]
    assert len(built.twt_to_optimize) == 0 and len(built.lines_excluded) == 0
    assert len(built.bus_to_optimize) == len(network.get_buses())
    assert built.parameters == parameters
    _assert_score_and_gradient(problem)


def test_loss_selection_by_ids_matches_its_filters(problem: TensioProblem):
    """The elements a filtered selection chose, given back as id lists, score the same."""
    reference = problem.process.loss
    selection = LossSelection(
        lines_to_optimize=reference.lines_to_optimize.index.to_list(),
        twt_to_optimize=reference.twt_to_optimize.index.to_list(),
        bus_to_optimize=reference.bus_to_optimize.index.to_list(),
    )
    created = TensioProblem(pn.load(_NETWORK_PATH), **{**_csv_descriptions(), "loss_selection": selection})
    decision, _ = created.get_zero_decision()
    expected, _ = problem.get_zero_decision()
    assert created.get_score(decision=decision)[0] == pytest.approx(problem.get_score(decision=expected)[0])


def test_loss_filters_narrow_the_default_selection(problem: TensioProblem):
    """The filters of a LossSelection select like the config form."""
    built = TensioProblem(pn.load(_NETWORK_PATH), loss_selection=LossSelection(min_nominal_v=200.0)).process.loss
    reference = problem.process.loss
    assert set(built.bus_to_optimize.index) == set(reference.bus_to_optimize.index)
    assert set(built.lines_to_optimize.index) == set(reference.lines_to_optimize.index)
    assert len(built.bus_to_optimize) < len(pn.load(_NETWORK_PATH).get_buses())


def test_descriptions_are_reusable():
    """The four descriptions are left as given: the same ones create several problems."""
    selection, parameters = LeverSelection(lines=False), LeverParameters(shunts={"beta": 2.0})
    first = TensioProblem(pn.load(_NETWORK_PATH), lever_selection=selection, lever_parameters=parameters)
    second = TensioProblem(pn.load(_NETWORK_PATH), lever_selection=selection, lever_parameters=parameters)
    assert first.process.levers is not second.process.levers
    assert _n_levers(first) == _n_levers(second)
    assert first.process.levers.parameters == second.process.levers.parameters == parameters


def test_a_selection_cannot_pass_for_parameters():
    """Selections and parameters are distinct: a key or an object of one is refused where the other is
    expected, instead of being silently ignored."""
    network = pn.load(_NETWORK_PATH)
    with pytest.raises(KeyError, match="NOT_A_LINE"):
        TensioProblem(network, loss_selection=LossSelection(lines_to_optimize=["NOT_A_LINE"]))
    with pytest.raises(TypeError, match="countries"):
        LossParameters(countries=["FR"])
    with pytest.raises(TypeError, match="lambda_j"):
        LossSelection(lambda_j=0.01)
    with pytest.raises(TypeError, match="max_logit"):
        LeverParameters(zones={"max_logit": 2.0})  # a parameter of the on/off families only
    with pytest.raises(TypeError, match="LeverParameters.shunts"):
        LeverParameters(shunts=True)  # a selection
    for wrong in ({"lever_selection": LeverParameters()}, {"lever_parameters": LeverSelection()},
                  {"loss_selection": LossParameters()}, {"loss_parameters": LossSelection()}):
        with pytest.raises(TypeError):
            TensioProblem(pn.load(_NETWORK_PATH), **wrong)


def test_use_parameters_keeps_the_selections(problem: TensioProblem):
    """Parameters given to a built problem replace all of its own and leave its levers and monitored elements."""
    process = problem.process
    before = (_n_levers(problem), len(process.loss.lines_to_optimize), process.levers.parameters, process.loss.parameters)
    try:
        process.use_parameters(lever_parameters=LeverParameters(shunts={"beta": 2.0}),
                               loss_parameters=LossParameters(lambda_j=0.5))
        assert process.controllable_shunts.parameters.beta == 2.0
        assert process.controllable_lines.parameters == LeverParameters().lines  # all of them: back to the defaults
        assert process.loss.parameters == LossParameters(lambda_j=0.5)
        assert (_n_levers(problem), len(process.loss.lines_to_optimize)) == before[:2]
    finally:
        process.use_parameters(lever_parameters=before[2], loss_parameters=before[3])

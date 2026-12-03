# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The in-actor retreat: a diverged member returns a retreat gradient instead of raising.

This is the path the trainer relies on — ``batch.get_gradient`` must never crash on one bad member —
and the one a converging batch test never exercises, so it is pinned here directly on the real ieee118
network (divergence is forced by stubbing the process, but the decision / zero graphs and a real
successful gradient are the network's own):

* ``TensioProblem.get_gradient`` turns a raised gradient into the simulation's retreat,
  ``retreat_scale·(decision - zero)``, toward the ZERO decision, with the coefficient of its
  ``SimulationParameters``, 0.01 by default;
* ``get_score`` on a decision whose injection raises scores NaN instead of raising.
"""
import copy
import os

import numpy as np
import pytest
from omegaconf import DictConfig

from tensio.problem import TensioProblem
from tensio.process import SimulationParameters
from tensio.process import process as process_module
from tests.from_files import problem_from_files

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")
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
_DIVERGE = RuntimeError("AC load flow diverged at the injected decision")


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    return problem_from_files(network_path=_NETWORK_PATH, lines_path=_LINES_PATH,
                                shunts_path=_SHUNTS_PATH, secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH,
                                cfg=_CFG)


def _perturbed_decision(problem: TensioProblem):
    """The network's zero decision, moved off zero so (decision - zero) is a non-trivial direction."""
    dec, _ = problem.get_zero_decision()
    dec = copy.deepcopy(dec)
    rng = np.random.default_rng(0)
    for hes in dec.hyper_edge_sets.values():
        hes.feature_array = rng.normal(size=np.asarray(hes.feature_array).shape)
    return dec


@pytest.fixture
def diverge(monkeypatch):
    """Make the gradient computation raise like a diverged load flow, leaving the retreat wrapper in
    TensioProcess.get_gradient as the code under test."""
    def _raise(process, decision):
        raise _DIVERGE
    return lambda: monkeypatch.setattr(process_module, "decision_gradient", _raise)


def test_retreat_on_divergence_returns_scaled_offset_to_zero(problem, diverge):
    """By default a diverged gradient becomes 0.01·(decision - zero), no exception, flagged in info."""
    dec = _perturbed_decision(problem)
    zero, _ = problem.get_zero_decision()
    diverge()
    grad, info = problem.get_gradient(decision=dec, step_with_metrics=True)

    assert info["compute_gradient"]["retreat"] is True
    assert problem.get_gradient(decision=dec)[1] == {}  # the metrics only on a step that collects them
    for key in grad.hyper_edge_sets:
        expected = 0.01 * (np.asarray(dec.hyper_edge_sets[key].feature_array)
                           - np.asarray(zero.hyper_edge_sets[key].feature_array))
        np.testing.assert_allclose(np.asarray(grad.hyper_edge_sets[key].feature_array), expected, rtol=1e-6)


def test_gradient_failure_is_logged_without_metrics(problem, diverge, caplog):
    """A failed gradient leaves a trace on a step that collects no metrics too."""
    dec = _perturbed_decision(problem)
    diverge()
    with caplog.at_level("WARNING", logger="tensio"):
        problem.get_gradient(decision=dec)
    assert str(_DIVERGE) in caplog.text


def test_retreat_scale_is_a_parameter_of_the_simulation(problem, diverge):
    """The retreat is what the simulation sends back without an operating point: its scale is the
    simulation's parameter, which a run may replace."""
    dec = _perturbed_decision(problem)
    process = problem.process
    saved = process.simulation.parameters
    assert saved == SimulationParameters() and saved.retreat_scale == 0.01
    diverge()
    try:
        process.use_parameters(simulation_parameters=SimulationParameters(retreat_scale=0.5))
        grad, _ = problem.get_gradient(decision=dec)
        for key in grad.hyper_edge_sets:
            np.testing.assert_allclose(np.asarray(grad.hyper_edge_sets[key].feature_array),
                                       0.5 * np.asarray(dec.hyper_edge_sets[key].feature_array), rtol=1e-6)
        with pytest.raises(TypeError, match="SimulationParameters"):
            process.use_parameters(simulation_parameters={"retreat_scale": 0.5})
    finally:
        process.use_parameters(simulation_parameters=saved)


def test_gradient_info_has_timings(problem):
    """On a converged decision get_gradient reports its duration and no retreat flag."""
    zero, _ = problem.get_zero_decision()
    grad, info = problem.get_gradient(decision=zero, step_with_metrics=True)
    assert set(grad.hyper_edge_sets) == set(zero.hyper_edge_sets)
    cg = info["compute_gradient"]
    assert "retreat" not in cg, cg
    assert float(cg["timings"]["gradient"]) >= 0.0


def _half_injectable_decision(problem: TensioProblem):
    """Switches shunts and lines (injected first), then a NaN secondary voltage control target that pypowsybl rejects: the
    injection raises with the network half-changed."""
    dec = copy.deepcopy(problem.get_zero_decision()[0])
    for key, hes in dec.hyper_edge_sets.items():
        shape = np.asarray(hes.feature_array).shape
        nan_target = key == "controllable_secondary_voltage_control_zones"
        hes.feature_array = np.full(shape, np.nan) if nan_target else np.full(shape, -10.0)
    return dec


def test_score_failure_is_nan_not_raise(problem):
    """A decision whose injection raises scores NaN with converged False, and the network left
    half-injected is not mistaken for the previous decision's solved state: scoring that decision again
    re-injects it (the shunts the failed decision switched off are back)."""
    zero, _ = problem.get_zero_decision()

    def shunts():
        return problem.process.network.get_shunt_compensators()["section_count"].copy()

    zero_score, _ = problem.get_score(decision=zero)
    zero_shunts = shunts()

    score, info = problem.get_score(decision=_half_injectable_decision(problem), step_with_metrics=True)
    assert np.isnan(score)
    assert info["compute_score"]["converged"] is False
    assert "error" in info["compute_score"]
    assert not shunts().equals(zero_shunts), "the failed decision must have switched shunts before raising"

    assert problem.get_score(decision=zero)[0] == pytest.approx(zero_score, rel=1e-9)
    assert shunts().equals(zero_shunts)

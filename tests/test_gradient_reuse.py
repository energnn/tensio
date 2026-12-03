# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""get_gradient reuses the load flow a preceding get_score ran at the same decision.

In the descent loop get_score and get_gradient are called at the same decision; previously each ran its
own AC load flow. TensioProcess now tracks the decision the network is solved at (_ensure_solved), so the
second call reuses the first's operating point. This pins both properties: the reuse happens (no extra
load flow), and the reused gradient is bit-for-bit the same as one computed from its own fresh solve.
"""
import copy
import os

import numpy as np
import pytest
from omegaconf import DictConfig

import tensio.process.objective.score as score_module
from tensio.problem import TensioProblem
from tests.from_files import problem_from_files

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
_NETWORK = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    return problem_from_files(network_path=_NETWORK, lines_path=_LINES, shunts_path=_SHUNTS,
                                secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL, cfg=_CFG)


def test_get_gradient_reuses_the_score_load_flow(problem: TensioProblem, monkeypatch) -> None:
    calls = {"n": 0}
    real_run_simulation = score_module.run_simulation

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return real_run_simulation(*args, **kwargs)

    monkeypatch.setattr(score_module, "run_simulation", _counting)

    proc = problem.process
    zero_decision, _ = problem.get_zero_decision()

    # Reference: a gradient computed from its OWN fresh solve (no operating point is known yet).
    proc._solved_key = None
    n0 = calls["n"]
    grad_fresh, _ = problem.get_gradient(decision=zero_decision)
    assert calls["n"] - n0 == 1, "fresh gradient should run exactly one load flow"

    # Descent pattern: score first (solves), then gradient reuses that operating point.
    proc._solved_key = None  # as if the decision just changed and nothing is solved at it yet
    n1 = calls["n"]
    problem.get_score(decision=zero_decision)
    assert calls["n"] - n1 == 1, "get_score should run exactly one load flow"
    n2 = calls["n"]
    grad_reuse, _ = problem.get_gradient(decision=zero_decision)
    assert calls["n"] == n2, "get_gradient re-ran a load flow instead of reusing the score's"

    # The reused gradient is identical to the one from a fresh solve.
    assert set(grad_fresh.hyper_edge_sets) == set(grad_reuse.hyper_edge_sets)
    for key in grad_fresh.hyper_edge_sets:
        a = np.asarray(grad_fresh.hyper_edge_sets[key].feature_array)
        b = np.asarray(grad_reuse.hyper_edge_sets[key].feature_array)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, err_msg=key)


def test_a_changed_decision_forces_a_new_solve(problem: TensioProblem, monkeypatch) -> None:
    calls = {"n": 0}
    real_run_simulation = score_module.run_simulation

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return real_run_simulation(*args, **kwargs)

    monkeypatch.setattr(score_module, "run_simulation", _counting)

    proc = problem.process
    zero_decision, _ = problem.get_zero_decision()
    # A genuinely different decision (deep-copied — get_zero_decision returns a shared reference). A small
    # continuous secondary voltage control shift keeps the load flow convergent while changing the decision fingerprint.
    other = copy.deepcopy(zero_decision)
    zones = "controllable_secondary_voltage_control_zones"
    other.hyper_edge_sets[zones].feature_array = np.asarray(other.hyper_edge_sets[zones].feature_array) + 0.5

    proc._solved_key = None
    problem.get_score(decision=zero_decision)  # solves at the zero decision
    n = calls["n"]
    problem.get_gradient(decision=other)  # a different decision — must NOT reuse; must solve
    assert calls["n"] - n == 1, "a different decision must trigger a fresh load flow"

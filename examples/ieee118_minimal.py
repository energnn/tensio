# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Minimal tensio example on the IEEE 118-bus network used by the test suite.

Builds one :class:`~tensio.problem.TensioProblem` and calls, at the zero decision (the network as given),
the three methods the EnerGNN trainer uses: ``get_context``, ``get_score`` and ``get_gradient``.

Run from a clone, after ``uv sync --locked``::

    .venv/bin/python examples/ieee118_minimal.py
"""
from pathlib import Path

from omegaconf import DictConfig

from tensio.problem import TensioProblem

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"

# Same settings as tests/test_problem.py.
CFG = DictConfig({
    "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
    "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
    "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
    "objective_function": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
})

FAMILIES = ("controllable_shunts", "controllable_lines", "controllable_secondary_voltage_control_zones")
SCORE_TERMS = ("line_overflow_score", "twt_overflow_score", "bus_voltage_score", "line_joule_score", "twt_joule_score")


def main() -> None:
    problem = TensioProblem.create(
        network_path=str(DATA / "networks" / "ieee118.xiidm"),
        lines_path=str(DATA / "config" / "controllable_lines.csv"),
        shunts_path=str(DATA / "config" / "controllable_shunts.csv"),
        secondary_voltage_control_path=str(DATA / "config" / "secondary_voltage_control_zones.csv"),
        cfg=CFG,
    )

    # x, the context: the network as a graph, one hyper-edge set per element type.
    context, _ = problem.get_context()
    print("context:", {name: hes.n_obj for name, hes in context.hyper_edge_sets.items()})

    # y, the decision: one value per lever. All zeros leaves the network as it is.
    decision, _ = problem.get_zero_decision()
    print("levers:", {key: decision.hyper_edge_sets[key].n_obj for key in FAMILIES})

    # f(y; x), the score, lower is better: two AC load flows on a metrics step (one before the decision,
    # for the delta_* metrics).
    score, info = problem.get_score(decision=decision, step_with_metrics=True)
    terms = info["compute_score"]
    print(f"score: {score:.6g} (load flow converged: {terms['converged']})")
    for key in SCORE_TERMS:
        print(f"  {key}: {terms[key]:.6g}")

    # The gradient of the score with respect to y, shaped like the decision.
    gradient, _ = problem.get_gradient(decision=decision)
    print("gradient:", {key: gradient.hyper_edge_sets[key].feature_array.shape for key in FAMILIES})


if __name__ == "__main__":
    main()

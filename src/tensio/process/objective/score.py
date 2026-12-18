# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The objective of a decision, as the chain of its three blocks: the levers turn the decision into physical
actions on the network (:mod:`.levers`), the simulation solves it with an AC load flow (:mod:`.simulation`),
and the loss reads the solved state (:mod:`.loss`). The gradient runs the same chain backward
(:mod:`tensio.process.objective.gradient`).

The functions take the :class:`~tensio.process.TensioProcess` that holds the network and the three blocks.
The simulation remembers which decision the network is solved at, so a score and a gradient at the same
decision share one load flow.
"""
from typing import TYPE_CHECKING

import numpy as np
from energnn.graph import Graph

from .levers.metrics import member_lever_metrics
from .loss import SCORE_TERMS

if TYPE_CHECKING:
    from ..process import TensioProcess


def decision_key(decision: Graph) -> tuple:
    """A cheap, value-based fingerprint of a decision's lever settings — used to detect when the
    network is already injected + solved at this exact decision (so the second of get_score /
    get_gradient at the same decision can reuse the first's load flow)."""
    return tuple(
        (name, np.asarray(decision.hyper_edge_sets[name].feature_array).tobytes())
        for name in sorted(decision.hyper_edge_sets)
    )


def ensure_solved(process: "TensioProcess", decision: Graph, report_node=None) -> bool:
    """The first two blocks: the levers inject *decision* and the simulation runs one AC load flow, UNLESS
    the network is already injected and solved at this exact decision, in which case that operating point is
    reused. This is what makes the descent's get_score and get_gradient at the same decision share a single
    load flow instead of each running its own. Returns whether the (new or reused) operating point converged.
    """
    # With the lever parameters: they change what the same decision injects.
    key, simulation = (decision_key(decision), process.levers.parameters), process.simulation
    if simulation.solved_at != key:
        # The network's lever state is about to change: any previously-solved operating point is stale, even
        # if an injection below raises halfway.
        simulation.invalidate()
        process.levers.inject_decision(decision, process.network)
        simulation.run(process.network, at=key, report_node=report_node)
    return simulation.converged


def decision_score(process: "TensioProcess", decision: Graph, *, step_with_metrics: bool = False,
                   report_node=None) -> tuple[float, dict]:
    """Inject *decision* and evaluate the objective.

    When ``step_with_metrics=True``, an extra AC load-flow is run on the pre-decision
    state so that delta metrics can be computed (cost of one additional
    simulation per call).

    Args:
        decision: Decision to evaluate.
        step_with_metrics: If True, populate ``infos["compute_score"]`` with per-term
                  breakdown, monitoring metrics, and delta keys comparing the
                  post-decision state against the pre-decision baseline.

    Returns:
        ``(score, infos)`` where ``infos["compute_score"]`` is a dict
        containing (when ``step_with_metrics=True``):

        * ``score``, ``line_overflow_score``, ``twt_overflow_score``,
          ``bus_voltage_score``, ``line_joule_score``, ``twt_joule_score``
        * ``delta_<key>`` for each of the above
        * ``other``: raw physical monitoring metrics
          (``n_line_violations``, ``max_line_overflow_pu``,
          ``n_twt_violations``, ``max_twt_overflow_pu``,
          ``n_bus_v_high``, ``n_bus_v_low``,
          ``max_v_overrange_kv``, ``max_v_underrange_kv``,
          ``total_losses_mw``)
        * ``delta_<key>`` for each monitoring metric

        and ``infos["levers"]`` (when ``step_with_metrics=True``), the lever metrics of *decision*
        (:func:`~tensio.process.objective.levers.metrics.member_lever_metrics`).

        A decision whose injection or load flow raises scores NaN with ``converged: False`` and the
        ``error`` instead of raising, so a metrics step of the training gradient survives to its retreat.
    """
    # The lever metrics read the decision only: they are there whatever becomes of the load flow.
    infos = {"levers": member_lever_metrics(process.levers.metric_values(decision))} if step_with_metrics else {}
    simulation, loss, network = process.simulation, process.loss, process.network
    if step_with_metrics:
        # The baseline of the delta metrics: the network as it is before the decision, solved again.
        simulation.run(network, report_node=report_node)
        _, baseline_info = loss(network, step_with_metrics=True)
    # Levers then simulation (or the reuse of an existing solve at this decision), then the loss reads the
    # solved network.
    try:
        converged = ensure_solved(process, decision, report_node=report_node)
    except Exception as exc:  # noqa: BLE001 - any failure at this decision scores NaN, never crashes the step
        return float("nan"), {**infos, "compute_score": {"converged": False, "error": f"{type(exc).__name__}: {exc}"}}
    score, compute_info = loss(network, step_with_metrics=step_with_metrics)
    # Convergence is always surfaced, even on the light path, so callers (e.g. the descent loop) can detect
    # and reject a step whose load flow diverged: the nansum-based score collapses a diverged state to 0.0.
    compute_info["converged"] = converged
    compute_info["n_lf_iterations"] = simulation.n_iterations
    infos["compute_score"] = compute_info
    if step_with_metrics:
        for key in ("score", *SCORE_TERMS):
            compute_info[f"delta_{key}"] = compute_info[key] - baseline_info[key]
        for key, val in compute_info.get("other", {}).items():
            if key in baseline_info.get("other", {}):
                compute_info[f"delta_{key}"] = val - baseline_info["other"][key]
    return score, infos

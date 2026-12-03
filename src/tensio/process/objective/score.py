# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The objective of a decision, as the chain of its three operations: the levers turn the decision into
physical actions on the network (:mod:`.levers`), an AC load flow solves it (:mod:`.simulation`), and the loss
reads the solved state (:mod:`.loss`). The gradient differentiates the same chain
(:mod:`tensio.process.objective.gradient`).

The functions take the :class:`~tensio.process.TensioProcess` that holds the network, the levers, the loss
and which decision the network is currently solved at, so a score and a gradient at the same decision share
one load flow.
"""
from typing import TYPE_CHECKING

import numpy as np
from energnn.graph import Graph

from .levers.metrics import member_lever_metrics
from .loss import SCORE_TERMS
from .simulation import run_simulation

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


def inject_decision(process: "TensioProcess", decision: Graph) -> None:
    """Step 1: the levers apply *decision* to the network."""
    # The network's lever state is about to change: any previously-solved operating point is stale, even
    # if an injection below raises halfway.
    process._solved_key = None
    process._solved_n_lf_iterations = float("nan")
    process.levers.inject_decision(decision, process.network)


def ensure_solved(process: "TensioProcess", decision: Graph, report_node=None) -> bool:
    """Steps 1 and 2: inject *decision* and run one AC load flow, UNLESS the network is already injected and
    solved (converged) at this exact decision — in which case reuse that operating point. This is what makes
    the descent's get_score and get_gradient at the same decision share a single load flow instead of
    each running its own. Returns whether the (new or reused) operating point converged.
    """
    key = decision_key(decision)
    if process._solved_key != key:
        inject_decision(process, decision)  # resets process._solved_key to None
        lf_metrics = {}
        process._solved_converged = run_simulation(process.network, report_node=report_node, metrics_out=lf_metrics)
        process._solved_n_lf_iterations = float(lf_metrics.get("n_lf_iterations", np.nan))
        process._solved_key = key
    return process._solved_converged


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
    if step_with_metrics:
        _, baseline_info = process.loss(network=process.network, step_with_metrics=True, report_node=report_node)
    # Inject + one load flow (or reuse an existing solve at this decision), then evaluate the loss
    # on that already-solved network — precomputed_converged skips the loss's own load flow.
    try:
        converged = ensure_solved(process, decision, report_node=report_node)
    except Exception as exc:  # noqa: BLE001 - any failure at this decision scores NaN, never crashes the step
        return float("nan"), {**infos, "compute_score": {"converged": False, "error": f"{type(exc).__name__}: {exc}"}}
    score, compute_info = process.loss(
        network=process.network, step_with_metrics=step_with_metrics, precomputed_converged=converged, report_node=report_node
    )
    compute_info["n_lf_iterations"] = process._solved_n_lf_iterations
    infos["compute_score"] = compute_info
    if step_with_metrics:
        for key in ("score", *SCORE_TERMS):
            compute_info[f"delta_{key}"] = compute_info[key] - baseline_info[key]
        for key, val in compute_info.get("other", {}).items():
            if key in baseline_info.get("other", {}):
                compute_info[f"delta_{key}"] = val - baseline_info["other"][key]
    return score, infos

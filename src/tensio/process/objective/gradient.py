# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The gradient of the objective with respect to a decision: the chain rule over the same three operations
as the score (:mod:`.score`), each differentiated where it lives — JAX autodiff of the loss
(:func:`~tensio.process.objective.loss.output_cotangents`), pypowsybl ``run_adjoint`` for the AC power flow
(:mod:`.simulation.adjoint`) and JAX autodiff of each lever family's relaxation (:mod:`.levers.relaxation`).

The chain rule is split at the physics. The forward is an eager read of the raw monitored outputs
``y = (v, i1, i2, p1, p2)`` at the converged state; the jitted autodiff of the pure-JAX
:func:`~tensio.process.objective.loss.tensio_loss` gives the output cotangent ``ybar = dL/dy``; pypowsybl
``run_adjoint`` contracts it into ``theta_bar = Sᵀ·ybar`` (one transpose solve); and a jitted
``jax.grad`` of the family's relaxation + prior surrogate (:mod:`tensio.process.objective.levers.relaxation`) maps
``theta_bar`` to ``d(score)/ddelta``.
Only arrays ever enter jax — the network is never captured in a traced closure — so every jit compiles
once and is reused across steps.

:func:`decision_gradient` is the entry point, what ``TensioProcess.get_gradient`` runs: all the lever families
for one problem from one warm load flow and ONE ``run_adjoint``, the decision-space wrap being the STE
relaxation + ``alpha_reg`` prior for the binary families and a linear map for the continuous ones (secondary voltage control zones, generator voltage setpoints).
Changing the loss or the relaxation only means editing the JAX functions; autodiff does the rest.

An on/off lever switches by a finite jump, which its local slope misjudges. With a family's ``lookahead``
set, the levers a step of that size would switch are switched for real, all together, and the gradient at
that trial state corrects theirs (:func:`_look_ahead`).

:func:`retreat_gradient` is the surrogate used when the load flow diverges and no real gradient exists.

Under the SGD update ``decision -= lr·grad``, returning ``grad = scale·decision`` moves the decision
toward the zero decision (all zeros: the network's own lever state, a feasible reference) instead of
dead-ending on a diverged operating point. This is what lets a descent — or a training step — continue past a member
whose physics blew up.

A LIBRARY capability, not a descent-loop-only one: a descent loop still catches divergence and calls this, but now the gradient
methods (``TensioProblem.get_gradient`` and, through it, the batch actors the trainer drives) can return a
retreat gradient IN PLACE OF RAISING, so a diverged member never crashes a batched/training step.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
from energnn.graph import Graph
from pypowsybl.sensitivity import SensitivityVariableType

from .levers.relaxation import binary_grad_delta, decision_space_gradient, linear_grad_delta
from .loss import _loss_cotangents_jit, output_cotangents
from .score import ensure_solved
from .simulation.adjoint import run_adjoint_fused

logger = logging.getLogger("tensio")  # share the "tensio" logger like the rest of the package

# Expected executables per process: with the dataset max it is 5 (loss, binary grad x shunts/lines, linear
# grad x zones/generators). Past this, something is keying the cache that should not (a new scalar type, a caller without the
# dataset max cycling through networks of different sizes) -> warn, once.
_COMPILE_BUDGET = 32
_budget_warned = False


def jit_cache_sizes() -> dict[str, int]:
    """Compiled executables held by each vjp jit in this process (for tests and monitoring)."""
    fns = {"loss_cotangents": _loss_cotangents_jit, "binary_grad_delta": binary_grad_delta,
           "linear_grad_delta": linear_grad_delta}
    return {name: fn._cache_size() for name, fn in fns.items()}


def _check_compile_budget() -> None:
    """Warn once if the jits hold more executables than ``_COMPILE_BUDGET`` (the cache never evicts)."""
    global _budget_warned
    if _budget_warned:
        return
    try:
        sizes = jit_cache_sizes()
    except AttributeError:  # _cache_size is private JAX API; do not break the gradient if it goes away
        return
    if sum(sizes.values()) > _COMPILE_BUDGET:
        _budget_warned = True
        logger.warning("vjp jits hold %s compiled executables (budget %d): something is recompiling "
                       "(new input shapes or scalar types) and host memory will grow.", sizes, _COMPILE_BUDGET)


def decision_gradient(process, decision):
    """Full per-family ``d(score)/ddelta`` for one problem, shaped like *decision*.

    Injects *decision* and solves ONE load flow (or reuses the one a preceding ``get_score`` ran at the
    same decision); ``ybar = dL/dy`` is computed once from it and a single ``run_adjoint`` — reusing that
    warm ``networkCacheEnabled`` cache — contracts it for all the families. Raises when the load flow
    diverges: there is no operating point to linearise about.
    """
    if not ensure_solved(process, decision):
        raise RuntimeError("AC load flow diverged at the injected decision; cannot take the adjoint "
                           "gradient at this operating point")
    grad = copy.deepcopy(decision)
    families = [f for f in process.families if len(f.df)]  # an empty family has nothing to differentiate
    if not families:
        return grad
    obj, network = process.loss, process.network
    pad = getattr(process, "jit_pad_shapes", None) or {}

    # The physics runs EAGERLY (pypowsybl) and only ARRAYS enter jax, so the network is never captured in
    # a jax closure: the trace is stable across steps (no host-RAM leak) and every jit is cache-reused.
    # Chain rule: ybar = dL/dy; theta = Sᵀ·ybar (run_adjoint); grad_delta = (dp_phys/ddelta)ᵀ·theta + prior.
    ybar = output_cotangents(obj, network, pad)
    thetas = run_adjoint_fused(
        network, obj.bus_to_optimize.index, obj.lines_to_optimize.index.append(obj.twt_to_optimize.index),
        [(f.name, f.variable_type, f.df.index.to_list()) for f in families], ybar)
    adjoint_families = [(f.name, f.variable_type, f.df.index.to_list()) for f in families]
    specs = {f.key: f.relaxation(network) for f in families}

    def write(f, theta) -> None:
        delta = np.asarray(decision.hyper_edge_sets[f.key].feature_array)[:, 0]
        g = decision_space_gradient(specs[f.key], delta, theta, pad.get("levers", {}).get(f.key))
        if hasattr(f, "project_gradient"):  # a lever stopped at a bound takes no push further out
            g = f.project_gradient(decision.hyper_edge_sets[f.key], g)
        grad.hyper_edge_sets[f.key].feature_array = g.reshape(-1, 1)

    for f in families:
        write(f, thetas[f.name])
    for f, theta in _look_ahead(process, decision, grad, families, adjoint_families, specs, thetas).items():
        write(f, theta)
    _check_compile_budget()
    return grad


def _look_ahead(process, decision, grad, families, adjoint_families, specs, thetas) -> dict:
    """The corrected ``theta_bar`` of the on/off families with levers about to switch, by family; empty when
    there is none (no extra cost then).

    A lever is about to switch when a step of its family's ``lookahead`` along ``-grad`` takes its logit
    across 0. Those are switched for real, all together, in a TRIAL decision: one more load flow and one more
    ``run_adjoint``. For each of them:

    * its slope becomes the mean of the local one and the trial one. It is the same seen from either side of
      the switch, so the lever settles on the side the mean points to instead of crossing back and forth, and
      it is the trapezoid estimate of what the switch really costs;
    * a line open at the trial state has no slope there (OpenLoadFlow gives none for a disconnected branch,
      powsybl/powsybl-open-loadflow#1617), and the cost along a line's admittance is far from linear anyway:
      when the trial state scores worse than the current one, the candidate lines get that measured rise as
      their slope, which pushes them back from the switch;
    * when the trial load flow diverges, every candidate gets its local slope reversed.

    The network is left solved at the trial decision; the next score or gradient solves it where it needs.
    """
    switching = {}
    for f in families:
        lookahead = float(getattr(f, "lookahead", 0.0) or 0.0)
        if not f.binary or lookahead <= 0.0:
            continue
        delta = np.asarray(decision.hyper_edge_sets[f.key].feature_array, dtype=float)[:, 0]
        ahead = delta - lookahead * np.asarray(grad.hyper_edge_sets[f.key].feature_array, dtype=float)[:, 0]
        spec = specs[f.key]
        on = spec["z0"] + delta * spec["factor"] > 0.0
        candidates = on != (spec["z0"] + ahead * spec["factor"] > 0.0)
        if candidates.any():
            switching[f] = (candidates, on, ahead)
    if not switching:
        return {}

    loss, network = process.loss, process.network
    current_score = loss(network=network, precomputed_converged=True)[0]
    trial = copy.deepcopy(decision)
    for f, (candidates, _on, ahead) in switching.items():
        values = np.asarray(trial.hyper_edge_sets[f.key].feature_array).copy()
        values[candidates, 0] = ahead[candidates]
        trial.hyper_edge_sets[f.key].feature_array = values

    converged = False
    try:
        converged = ensure_solved(process, trial)
    except Exception:  # a trial state that cannot be solved is a switch not to make
        logger.debug("look-ahead: the trial load flow raised", exc_info=True)
    if not converged:
        return {f: np.where(candidates, -thetas[f.name], thetas[f.name]) for f, (candidates, _, _) in switching.items()}

    rise = loss(network=network, precomputed_converged=True)[0] - current_score
    pad = getattr(process, "jit_pad_shapes", None) or {}
    trial_thetas = run_adjoint_fused(
        network, loss.bus_to_optimize.index, loss.lines_to_optimize.index.append(loss.twt_to_optimize.index),
        adjoint_families, output_cotangents(loss, network, pad))

    corrected = {}
    for f, (candidates, on, _ahead) in switching.items():
        theta = np.asarray(thetas[f.name], dtype=float)
        mean = 0.5 * (theta + np.asarray(trial_thetas[f.name], dtype=float))
        if f.variable_type == SensitivityVariableType.BRANCH_ADMITTANCE and rise > 0.0:
            # theta·scale stands for score(on) - score(off): the measured rise, signed by the side the line is on.
            scale = np.asarray(specs[f.key]["scale"], dtype=float)
            mean = np.where(on, -rise, rise) / np.where(scale != 0.0, scale, np.inf)
        corrected[f] = np.where(candidates, mean, theta)
    logger.debug("look-ahead: %d lever(s) about to switch, trial score %+.4g", sum(int(c.sum()) for c, _, _ in switching.values()), rise)
    return corrected


def retreat_gradient(decision: Graph, scale: float = 1.0) -> Graph:
    """Surrogate gradient ``scale·decision`` that retreats *decision* toward the zero decision.

    The effective retreat step is ``lr·scale·decision``: with ``lr·scale = 1`` it steps all the way to
    zero (more overshoots it), and *scale* tunes that independently of the learning rate.
    """
    grad = copy.deepcopy(decision)
    for hes in grad.hyper_edge_sets.values():
        hes.feature_array = scale * np.asarray(hes.feature_array, dtype=float)
    return grad

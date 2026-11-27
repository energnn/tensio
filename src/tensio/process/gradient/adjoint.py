# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Reverse-mode gradient of the objective: JAX autodiff of the loss, pypowsybl ``run_adjoint`` for
the AC power flow.

The chain rule is split at the physics. The forward is an eager read of the raw monitored outputs
``y = (v, i1, i2, p1, p2)`` at the converged state; the jitted autodiff of the pure-JAX
:func:`~tensio.process.objective.loss.tensio_loss` gives the output cotangent ``ybar = dL/dy``; pypowsybl
``run_adjoint`` contracts it into ``theta_bar = Sᵀ·ybar`` (one transpose solve); and a jitted
``jax.grad`` of the family's relaxation + prior surrogate (:mod:`tensio.process.gradient.relaxation`) maps
``theta_bar`` to ``d(score)/ddelta``.
Only arrays ever enter jax — the network is never captured in a traced closure — so every jit compiles
once and is reused across steps.

:func:`decision_gradient` is the entry point, what ``TensioProcess.get_gradient`` runs: all three families
for one problem from one warm load flow and ONE ``run_adjoint``, the decision-space wrap being the STE
relaxation + ``alpha_reg`` prior for the binary families and a linear map for the continuous secondary voltage control one.
Changing the loss or the relaxation only means editing the JAX functions; autodiff does the rest.
"""
from __future__ import annotations

import copy
import logging

import jax
import numpy as np
import pandas as pd
import pypowsybl as pp
import pypowsybl.network as pn
from pypowsybl.sensitivity import ContingencyContextType, SensitivityFunctionType, SensitivityVariableType

from ..objective.function import ObjectiveFunction
from ..objective.loss import loss_cotangents
from ..simulation import SENSITIVITY_PARAMETERS
from .jit_padding import as_scalar, pad1d, target_len
from .relaxation import binary_grad_delta, decision_space_gradient, linear_grad_delta

logger = logging.getLogger("tensio")  # share the "tensio" logger like the rest of the package


class LoadFlowDiverged(RuntimeError):
    """The AC load flow at a decision did not converge: there is no operating point to linearise about."""

# (matrix name -> branch function type) for the four branch factor matrices, in ObjectiveFunction.monitored_outputs order.
_BRANCH_MATRICES = (
    ("i1", SensitivityFunctionType.BRANCH_CURRENT_1),
    ("i2", SensitivityFunctionType.BRANCH_CURRENT_2),
    ("p1", SensitivityFunctionType.BRANCH_ACTIVE_POWER_1),
    ("p2", SensitivityFunctionType.BRANCH_ACTIVE_POWER_2),
)


def _main_synchronous_buses(network: pn.Network) -> pd.Index:
    """Bus-view ids of the main synchronous component, the only one OpenLoadFlow's sensitivity analysis solves."""
    buses = network.get_buses(attributes=["synchronous_component"])
    return buses.index[buses.synchronous_component == 0]


def _read_theta_bar(result, matrix_id: str, ids: list[str], label: str) -> np.ndarray:
    """theta_bar for one factor matrix, aligned to *ids*, filling an ABSENT lever with 0 — out loud.

    pypowsybl returns NaN (not 0) for a variable missing from theta_bar, which is how a lever whose
    element did not resolve in the solved network reads: disconnected shunt, line open at either end,
    pilot bus outside the main component. 0 is the right value for this step (that lever genuinely
    cannot move the score right now, and a line the descent just opened must not abort the run), but it
    must not be mistaken for "OpenLoadFlow forgot this lever", so the fill is logged.
    """
    raw = result.get_gradient(matrix_id).reindex(ids)
    absent = [vid for vid, missing in zip(ids, raw.isna().to_numpy()) if missing]
    if absent:
        logger.warning("adjoint[%s]: %d/%d lever(s) absent from theta_bar -> gradient forced to 0 for "
                       "them (element disconnected / open / outside the main component): %s%s",
                       label, len(absent), len(ids), absent[:10], " ..." if len(absent) > 10 else "")
    return raw.fillna(0.0).to_numpy()


@jax.jit
def _loss_cotangents_jit(v, i1, i2, p1, p2, v_min, v_max, lim1, lim2,
                         epsilon_v, epsilon_i, lambda_v, lambda_i, lambda_j):
    """ybar = dL/dy, jitted with the loss constants passed as ARGS (not baked): loss_constants rebuilds
    those arrays every step, so baking them (the plain loss_cotangents(**consts) form) keys a fresh
    compilation each step and leaks. As explicit args the trace is stable -> compiled once, reused."""
    return loss_cotangents(v, i1, i2, p1, p2, v_min=v_min, v_max=v_max, lim1=lim1, lim2=lim2,
                           epsilon_v=epsilon_v, epsilon_i=epsilon_i,
                           lambda_v=lambda_v, lambda_i=lambda_i, lambda_j=lambda_j)


# Expected executables per process: with the dataset max it is 4 (loss, binary grad x shunts/lines, linear
# grad). Past this, something is keying the cache that should not (a new scalar type, a caller without the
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


def _output_cotangents(obj: ObjectiveFunction, network: pn.Network, pad: dict) -> tuple[np.ndarray, ...]:
    """``ybar = dL/dy`` at the network's warm converged state: the physics forward (one raw read) then the
    jitted autodiff of ``tensio_loss``.

    Pads the reading lengths to a stable target so the jit compiles once instead of once per network size
    (jax.jit caches per shape and never evicts). Prefers the dataset-wide max (``pad``, from
    ``process.jit_pad_shapes``) -> ONE compile. Readings are padded with NaN (-> 0 cotangent via
    nansum/nan_to_num) and the limits with finite placeholders; each cotangent is sliced back to its real
    length before the adjoint.
    """
    consts = obj.loss_constants()
    v, i1, i2, p1, p2 = obj.monitored_outputs(network)
    n_bus, n_br = v.shape[0], i1.shape[0]
    nb, nbr = target_len(n_bus, pad.get("n_bus")), target_len(n_br, pad.get("n_branch"))
    ybar_p = _loss_cotangents_jit(
        pad1d(v, nb, np.nan), pad1d(i1, nbr, np.nan), pad1d(i2, nbr, np.nan),
        pad1d(p1, nbr, np.nan), pad1d(p2, nbr, np.nan),
        pad1d(consts["v_min"], nb, 0.0), pad1d(consts["v_max"], nb, 1.0),
        pad1d(consts["lim1"], nbr, 1.0), pad1d(consts["lim2"], nbr, 1.0),
        *(as_scalar(consts[k]) for k in ("epsilon_v", "epsilon_i", "lambda_v", "lambda_i", "lambda_j")))
    return (np.asarray(ybar_p[0])[:n_bus],) + tuple(np.asarray(ybar_p[k])[:n_br] for k in range(1, 5))


def decision_gradient(process, decision):
    """Full per-family ``d(score)/ddelta`` for one problem, shaped like *decision*.

    Injects *decision* and solves ONE load flow (or reuses the one a preceding ``get_score`` ran at the
    same decision); ``ybar = dL/dy`` is computed once from it and a single ``run_adjoint`` — reusing that
    warm ``networkCacheEnabled`` cache — contracts it for all three families. Raises when the load flow
    diverges (:class:`LoadFlowDiverged`): there is no operating point to linearise about.
    """
    if not process.ensure_solved(decision):
        raise LoadFlowDiverged("AC load flow diverged at the injected decision; cannot take the adjoint "
                               "gradient at this operating point")
    grad = copy.deepcopy(decision)
    families = [f for f in process.families if len(f.df)]  # an empty family has nothing to differentiate
    if not families:
        return grad
    obj, network = process.objective_function, process.network
    pad = getattr(process, "jit_pad_shapes", None) or {}

    # The physics runs EAGERLY (pypowsybl) and only ARRAYS enter jax, so the network is never captured in
    # a jax closure: the trace is stable across steps (no host-RAM leak) and every jit is cache-reused.
    # Chain rule: ybar = dL/dy; theta = Sᵀ·ybar (run_adjoint); grad_delta = (dp_phys/ddelta)ᵀ·theta + prior.
    ybar = _output_cotangents(obj, network, pad)
    thetas = run_adjoint_fused(obj, network, [(f.name, f.variable_type, f.df.index.to_list()) for f in families], ybar)

    for f in families:
        delta = np.asarray(decision.hyper_edge_sets[f.key].feature_array)[:, 0]
        g = decision_space_gradient(f.relaxation(network), delta, thetas[f.name], pad.get("levers", {}).get(f.key))
        grad.hyper_edge_sets[f.key].feature_array = g.reshape(-1, 1)
    _check_compile_budget()
    return grad


# =====================================================================================================
# Fused adjoint — all lever families in ONE run_adjoint (one transpose solve). The cotangent ybar is
# identical across families (same monitored functions, same loss, same state); only the per-variable
# contraction differs.
# =====================================================================================================
def run_adjoint_fused(obj: ObjectiveFunction, network: pn.Network,
                      families: list[tuple[str, SensitivityVariableType, list[str]]],
                      ybar: tuple) -> dict[str, np.ndarray]:
    """ONE ``run_adjoint`` covering several families -> ``{name: theta_bar}``.

    *families* is ``[(name, variable_type, variable_ids), ...]``. Each family gets its own five function
    matrices (ids suffixed by name) — a matrix pins ONE variable type, but a single analysis may hold
    many, and OLF then does one scatter, ONE transpose solve, and one contraction per variable group.

    COTANGENT INVARIANT: the binding merges cotangents by ``(functionType, functionId)`` with a **sum**,
    so a function declared by several families must have its contributions SUM to ``ybar``. The real
    ``ybar`` therefore goes on the first family's matrices and ZEROS on the rest. A family's direct term
    (the branch-admittance self-pair) is unaffected: it reads the MERGED map by ``(type, id)``, so it
    still sees the real ``ybar`` even though its own matrices were declared with zeros.
    """
    # TODO: remove the main-component filter once OLF returns 0 for an unresolved lever whatever its anchor
    # (fix on branch fix-adjoint-unresolved-lever); it stays harmless until then.
    # Only functions OpenLoadFlow solves enter the adjoint: the sensitivity analysis runs on the MAIN
    # SYNCHRONOUS component, so a monitored bus left with nothing connected (no longer a bus of the network,
    # its id would be rejected) or cut off in an island, and a monitored branch with neither side in it, are
    # left out. Their outputs read NaN, so their cotangents are 0 and nothing is lost. This is also what keeps
    # an unresolved lever (disconnected shunt, ...) at theta_bar = 0: OLF anchors each lever's factor on ONE
    # monitored function (the smallest by type then id) and, from v2.4.0, throws when that anchor does not
    # resolve either, so every function handed over must resolve.
    main_buses = _main_synchronous_buses(network)
    present = obj.bus_to_optimize.index.isin(main_buses)
    gone = ~obj.bus_to_optimize.index.isin(network.get_buses(attributes=[]).index)
    if gone.any():
        logger.warning("adjoint: %d monitored bus(es) left with nothing connected, out of the gradient: %s",
                       int(gone.sum()), obj.bus_to_optimize.index[gone].to_list())
    if (~present & ~gone).any():
        logger.debug("adjoint: %d monitored bus(es) outside the main component, out of the gradient: %s",
                     int((~present & ~gone).sum()), obj.bus_to_optimize.index[~present & ~gone].to_list())
    bus_ids = obj.bus_to_optimize.index[present].to_list()
    branches = network.get_branches(attributes=["bus1_id", "bus2_id"])
    branch_index = obj.lines_to_optimize.index.append(obj.twt_to_optimize.index)
    sides = branches.reindex(branch_index)
    in_main = (sides.bus1_id.isin(main_buses) | sides.bus2_id.isin(main_buses)).to_numpy()
    if not in_main.all():
        logger.debug("adjoint: %d monitored branch(es) outside the main component, out of the gradient: %s",
                     int((~in_main).sum()), branch_index[~in_main].to_list())
    branch_ids = branch_index[in_main].to_list()
    if not bus_ids and not branch_ids:
        logger.warning("adjoint: no monitored function in the main component -> theta_bar = 0")
        return {name: np.zeros(len(ids)) for name, _vt, ids in families}
    yv, yi1, yi2, yp1, yp2 = (np.asarray(x, dtype=float) for x in ybar)
    yv = yv[present]
    yi1, yi2, yp1, yp2 = (y[in_main] for y in (yi1, yi2, yp1, yp2))
    zero_bus, zero_branch = np.zeros(len(bus_ids)), np.zeros(len(branch_ids))

    analysis = pp.sensitivity.create_ac_analysis()
    cotangents: dict[str, np.ndarray] = {}
    for i, (name, variable_type, variable_ids) in enumerate(families):
        first = i == 0  # only the first family carries the real ybar; the rest contribute zeros
        analysis.add_factor_matrix(bus_ids, variable_ids, [], ContingencyContextType.NONE,
                                   SensitivityFunctionType.BUS_VOLTAGE, variable_type, f"v_{name}")
        cotangents[f"v_{name}"] = yv if first else zero_bus
        if branch_ids:
            for mat, ftype in _BRANCH_MATRICES:
                analysis.add_factor_matrix(branch_ids, variable_ids, [], ContingencyContextType.NONE,
                                           ftype, variable_type, f"{mat}_{name}")
            cotangents[f"i1_{name}"] = yi1 if first else zero_branch
            cotangents[f"i2_{name}"] = yi2 if first else zero_branch
            cotangents[f"p1_{name}"] = yp1 if first else zero_branch
            cotangents[f"p2_{name}"] = yp2 if first else zero_branch

    result = analysis.run_adjoint(network, cotangents=cotangents, parameters=SENSITIVITY_PARAMETERS)

    return {name: _read_theta_bar(result, f"v_{name}", ids, f"fused:{name}")
            for name, _vt, ids in families}


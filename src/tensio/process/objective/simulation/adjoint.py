# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The adjoint of the simulation: pypowsybl ``run_adjoint`` contracts a cotangent on the monitored outputs of
the AC load flow, ``ybar = dL/dy``, into ``theta_bar = Sᵀ·ybar`` on the levers' physical variables, in one
transpose solve at the converged state. It is the middle link of the gradient's chain rule
(:mod:`tensio.process.objective.gradient`)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pypowsybl as pp
import pypowsybl.network as pn
from pypowsybl.sensitivity import ContingencyContextType, SensitivityFunctionType, SensitivityVariableType

from .loadflow import SENSITIVITY_PARAMETERS

logger = logging.getLogger("tensio")  # share the "tensio" logger like the rest of the package

# (matrix name -> branch function type) for the four branch factor matrices, in the order of the cotangent.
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


# =====================================================================================================
# Fused adjoint — all lever families in ONE run_adjoint (one transpose solve). The cotangent ybar is
# identical across families (same monitored functions, same loss, same state); only the per-variable
# contraction differs.
# =====================================================================================================
def run_adjoint_fused(network: pn.Network, bus_index: pd.Index, branch_index: pd.Index,
                      families: list[tuple[str, SensitivityVariableType, list[str]]],
                      ybar: tuple) -> dict[str, np.ndarray]:
    """ONE ``run_adjoint`` covering several families -> ``{name: theta_bar}``.

    *bus_index* and *branch_index* are the monitored functions, the buses whose voltage and the branches
    whose currents and active powers the cotangent *ybar* ``= (v, i1, i2, p1, p2)`` is taken on, aligned
    with it.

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
    present = bus_index.isin(main_buses)
    gone = ~bus_index.isin(network.get_buses(attributes=[]).index)
    if gone.any():
        logger.warning("adjoint: %d monitored bus(es) left with nothing connected, out of the gradient: %s",
                       int(gone.sum()), bus_index[gone].to_list())
    if (~present & ~gone).any():
        logger.debug("adjoint: %d monitored bus(es) outside the main component, out of the gradient: %s",
                     int((~present & ~gone).sum()), bus_index[~present & ~gone].to_list())
    bus_ids = bus_index[present].to_list()
    branches = network.get_branches(attributes=["bus1_id", "bus2_id"])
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


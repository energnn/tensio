# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import logging
from importlib import resources

import pandas as pd
import pypowsybl.loadflow as lf
import pypowsybl.network as pn
import pypowsybl.sensitivity as ps
from pypowsybl.loadflow import Parameters

logger = logging.getLogger("tensio")

def failing_outer_loops(report_node) -> list[str]:
    """From an OLF load-flow ``ReportNode``, the outer loop(s) that ended unsuccessfully, as
    ``"<name> (<status>)"`` — e.g. ``["DistributedSlack (UNSTABLE)"]``. OLF emits an
    ``olf.outerLoopStatus`` node (severity ERROR) under the ``olf.OuterLoop`` that failed, so this pins
    *which* outer loop diverged, not just ``outerloopStatus=UNSTABLE``. Empty if none / unparseable."""
    import json
    try:
        root = json.loads(report_node.to_json()).get("reportRoot", {})
    except Exception:
        return []
    out: list[str] = []

    def walk(node, loop=None):
        key = node.get("messageKey", "")
        vals = {k: v.get("value") for k, v in node.get("values", {}).items()}
        if key == "olf.OuterLoop":
            loop = vals.get("outerLoopType", "?")
        elif key == "olf.outerLoopStatus" and loop is not None:
            out.append(f"{loop} ({vals.get('outerLoopStatus', '?')})")
        for child in node.get("children", []):
            walk(child, loop)

    walk(root)
    return out


TENSIO_DEFAULT_PARAMETERS = Parameters.from_json(
    resources.files("tensio")
    .joinpath("process/loadflow-parameters/default-loadflow-parameters.json")
    .read_text(encoding="utf-8")
)

# One load-flow parameter set for the whole pipeline: the scoring/descent load flow, the preparation
# verification load flow (``run_simulation``) and the sensitivity analysis all use it, so they share a
# single operating point. Every provider flag the pipeline relies on — secondaryVoltageControl,
# networkCacheEnabled, voltageRemoteControl — is set in the default JSON itself, so there is no legacy
# alternative and no required-override overlay.

# The sensitivity analysis must run on the same operating point as the objective, so it wraps the same
# parameter object. secondaryVoltageControl in particular has to be enabled (set in the JSON),
# otherwise the SVC pilot-point target-voltage sensitivities are identically zero.
SENSITIVITY_PARAMETERS = ps.Parameters(load_flow_parameters=TENSIO_DEFAULT_PARAMETERS)


def run_simulation(
    network: pn.Network,
    report_node=None,
    status_out: list | None = None,
    metrics_out: dict | None = None,
) -> bool:
    """Run one AC load flow on *network*, in place, with OpenLoadFlow and :data:`TENSIO_DEFAULT_PARAMETERS`.

    NaN bus voltages of the main synchronous component are first reset to nominal voltage.

    :param network: Network to solve.
    :param report_node: Optional pypowsybl ``ReportNode`` collecting the load-flow trace.
    :param status_out: If given, the first component's status detail is appended to it.
    :param metrics_out: If given, receives ``n_lf_iterations``.
    :returns: Whether the first component converged.
    """
    _remove_nans(network)
    kwargs = {"report_node": report_node} if report_node is not None else {}
    res = lf.run_ac(network, provider="OpenLoadFlow", parameters=TENSIO_DEFAULT_PARAMETERS, **kwargs)
    component = res[0]
    converged = component.status == lf.ComponentStatus.CONVERGED
    if metrics_out is not None:
        metrics_out["n_lf_iterations"] = component.iteration_count
    # First-component status detail, e.g. "FAILED (AC load flow completed with error
    # (solverStatus=UNREALISTIC_STATE, outerloopStatus=STABLE)), 3 iteration(s)".
    detail = f"{component.status.name} ({component.status_text}), {component.iteration_count} iteration(s)"
    if not converged and report_node is not None:  # name which outer loop failed, from the report tree
        oll = failing_outer_loops(report_node)
        if oll:
            detail += f"; failing outer loop(s): {', '.join(oll)}"
    if status_out is not None:  # let callers surface it in an error/report (see the preparation raises)
        status_out.append(detail)
    # Surface the OLF component status to ease debugging — especially a non-converged / outer-loop
    # FAILED run that still leaves finite-but-degenerate state. WARNING when not converged (always
    # visible), DEBUG otherwise (run_simulation is called many times per descent step).
    logger.log(logging.DEBUG if converged else logging.WARNING, "AC load flow status: %s", detail)
    return converged


def _remove_nans(network: pn.Network) -> None:
    """Replace NaN bus voltages in the main synchronous component with nominal voltage.

    Newton-Raphson can diverge if any bus carries NaN v_mag/v_angle (which happens routinely after
    disconnecting equipment).
    """
    buses = network.get_buses()
    nans = buses[(buses["v_mag"].isna()) & (buses.synchronous_component == 0)].copy()
    if nans.empty:
        return
    voltage_levels = network.get_voltage_levels()
    fixed = pd.merge(
        nans,
        voltage_levels[["nominal_v"]],
        how="left",
        left_on="voltage_level_id",
        right_index=True,
        validate="m:1",
    )
    fixed["v_mag"] = fixed["nominal_v"]
    fixed["v_angle"] = 0.0
    network.update_buses(fixed[["v_mag", "v_angle"]])

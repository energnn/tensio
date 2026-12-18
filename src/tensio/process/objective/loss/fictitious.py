# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Border-reduction equivalent injections, seen as fictitious loads.

pypowsybl exposes fictitious **loads** — ``get_loads(all_attributes=True)`` carries a ``fictitious``
boolean, a ``type`` that can be ``FICTITIOUS``, and the loads' ``p0`` / ``q0``. Bus-level
``fictitiousP0`` / ``fictitiousQ0`` are NOT surfaced by pypowsybl, so an equivalent injection is detected
as a fictitious load (``fictitious == True`` OR ``type == 'FICTITIOUS'``). The objective keeps branches
touching a voltage level with a large one out of the score (:func:`tainted_voltage_levels`).
"""
from __future__ import annotations

_EMPTY_COLS = ["id", "voltage_level_id", "p0", "q0", "connected"]


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def fictitious_loads(network) -> list[dict]:
    """Every fictitious load in *network* as ``{id, voltage_level_id, p0, q0, connected}`` dicts."""
    try:
        df = network.get_loads(all_attributes=True)
    except Exception:  # noqa: BLE001 - loads may be absent
        return []
    if df is None or df.empty:
        return []
    df = df.reset_index()
    id_col = "id" if "id" in df.columns else df.columns[0]
    flag = df["fictitious"].astype(bool) if "fictitious" in df.columns else False
    typ = (df["type"].astype(str).str.upper() == "FICTITIOUS") if "type" in df.columns else False
    mask = flag | typ
    ff = df[mask]
    out = []
    for _, r in ff.iterrows():
        out.append({
            "id": str(r[id_col]),
            "voltage_level_id": str(r.get("voltage_level_id", "")),
            "p0": _f(r.get("p0")), "q0": _f(r.get("q0")),
            "connected": bool(r.get("connected", True)),
        })
    return out


def tainted_voltage_levels(network, p0_threshold: float = 10.0, q0_threshold: float = 10.0) -> dict:
    """Voltage levels carrying a large equivalent injection: ``{vl_id: (sum_p0, sum_q0)}``.

    A voltage level is *tainted* when its fictitious loads sum to more than ``p0_threshold`` MW OR
    ``q0_threshold`` MVar (absolute value: an equivalent injection feeds the branch whichever way it
    points). A branch touching such a voltage level carries current that the border reduction invented
    rather than current the real grid has, so its loading is not something the levers should chase.

    Only CONNECTED fictitious loads count: a disconnected one injects nothing, so it cannot explain
    any current.

    Thresholds are a magnitude in MW / MVar, so ``0`` taints any voltage level with a connected
    fictitious load at all, and a huge value taints none.
    """
    sums: dict[str, list] = {}
    for ld in fictitious_loads(network):
        if not ld["connected"]:
            continue
        vl = ld["voltage_level_id"]
        if not vl:
            continue
        agg = sums.setdefault(vl, [0.0, 0.0])
        if ld["p0"] == ld["p0"]:  # NaN-safe: a missing p0 contributes nothing rather than poisoning the sum
            agg[0] += ld["p0"]
        if ld["q0"] == ld["q0"]:
            agg[1] += ld["q0"]
    return {vl: (round(p, 1), round(q, 1)) for vl, (p, q) in sums.items()
            if abs(p) > p0_threshold or abs(q) > q0_threshold}

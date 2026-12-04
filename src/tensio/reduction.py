# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Reduce a network around the border of its home countries (the operator's own area, e.g. ``["FR"]``).

The home countries are the objective's monitored ``countries`` (see
:meth:`tensio.process.process.TensioProcess.build_from_files`), so the reduction and the monitored area cannot
disagree. Keep every home-country voltage level plus every foreign voltage level within ``n_hops``
of the border, then call pypowsybl's :meth:`Network.reduce_by_ids` (which cuts the boundary
lines into boundary/dangling lines so the reduced network stays solvable).

"Foreign" = any voltage level whose substation country is not a home country (including
voltage levels with no/unknown country). A foreign VL is kept iff its shortest-path distance
(in hops, over the VL adjacency graph) to the home-country set is ``<= n_hops`` — i.e. within
``n_hops`` of the border, since the nearest home-country VL on any path *is* the border.

This is an approximation: the removed foreign network beyond ``n_hops`` is frozen into boundary
injections at the base operating point, so the foreign reaction past the cut is not modelled.
Reduce on the raw imported network, before :func:`tensio.process.objective.levers.preparation.prepare_network`.
"""
import collections
import logging
from collections import deque
from collections.abc import Sequence

import pypowsybl.network as pn

logger = logging.getLogger("tensio")


def _voltage_level_adjacency(network: pn.Network) -> dict[str, set[str]]:
    """Undirected VL adjacency from every element that couples two voltage levels:
    lines, 2WT, 3WT, HVDC (via converter stations), and tie lines (via dangling lines)."""
    adj: dict[str, set[str]] = collections.defaultdict(set)

    def link(a, b) -> None:
        if isinstance(a, str) and isinstance(b, str) and a and b and a != b:
            adj[a].add(b)
            adj[b].add(a)

    lines = network.get_lines(attributes=["voltage_level1_id", "voltage_level2_id"])
    for a, b in zip(lines.voltage_level1_id, lines.voltage_level2_id):
        link(a, b)

    twt = network.get_2_windings_transformers(attributes=["voltage_level1_id", "voltage_level2_id"])
    for a, b in zip(twt.voltage_level1_id, twt.voltage_level2_id):
        link(a, b)

    try:
        twt3 = network.get_3_windings_transformers(
            attributes=["voltage_level1_id", "voltage_level2_id", "voltage_level3_id"])
        for a, b, c in zip(twt3.voltage_level1_id, twt3.voltage_level2_id, twt3.voltage_level3_id):
            link(a, b)
            link(a, c)
            link(b, c)
    except Exception:  # element type absent in this network
        pass

    # HVDC: resolve each converter station to its voltage level, then link the two ends.
    try:
        hvdc = network.get_hvdc_lines(attributes=["converter_station1_id", "converter_station2_id"])
        if len(hvdc):
            station_vl: dict[str, str] = {}
            for getter in ("get_vsc_converter_stations", "get_lcc_converter_stations"):
                try:
                    st = getattr(network, getter)(attributes=["voltage_level_id"])
                    station_vl.update(st["voltage_level_id"].to_dict())
                except Exception:
                    pass
            for s1, s2 in zip(hvdc.converter_station1_id, hvdc.converter_station2_id):
                link(station_vl.get(s1), station_vl.get(s2))
    except Exception:
        pass

    # Tie lines: link the voltage levels of their two paired dangling lines.
    try:
        ties = network.get_tie_lines(attributes=["dangling_line1_id", "dangling_line2_id"])
        if len(ties):
            dl_vl = network.get_boundary_lines(attributes=["voltage_level_id"])["voltage_level_id"].to_dict()
            for d1, d2 in zip(ties.dangling_line1_id, ties.dangling_line2_id):
                link(dl_vl.get(d1), dl_vl.get(d2))
    except Exception:
        pass

    return adj


def _as_country_list(home_countries: str | Sequence[str]) -> list[str]:
    """A bare ``"FR"`` means ``["FR"]`` (not the countries ``"F"`` and ``"R"``)."""
    return [home_countries] if isinstance(home_countries, str) else list(home_countries)


def voltage_levels_to_keep(network: pn.Network, home_countries: str | Sequence[str], n_hops: int = 3) -> list[str]:
    """Home-country VLs + foreign VLs within ``n_hops`` of the border. See module docstring."""
    home_countries = _as_country_list(home_countries)
    vls = network.get_voltage_levels(attributes=["substation_id"])
    subs = network.get_substations(attributes=["country"])
    vl_country = vls["substation_id"].map(subs["country"])

    home = set(vls.index[vl_country.isin(home_countries)])
    if not home:
        raise ValueError(f"no voltage level found for home countries {home_countries!r} — nothing to keep")
    foreign = set(vls.index) - home

    adj = _voltage_level_adjacency(network)

    # Multi-source BFS from the whole home set: distance = hops from the nearest home VL.
    dist = {vl: 0 for vl in home}
    queue = deque(home)
    kept_foreign: set[str] = set()
    while queue:
        u = queue.popleft()
        if dist[u] >= n_hops:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                if v in foreign:
                    kept_foreign.add(v)
                queue.append(v)

    return sorted(home | kept_foreign)


def reduce_to_border(network: pn.Network, home_countries: str | Sequence[str], n_hops: int = 3,
                     with_boundary_lines: bool = True) -> dict:
    """Reduce *network* in place to the border neighbourhood (``n_hops``) of *home_countries*.

    Returns a small stats dict. ``with_boundary_lines=True`` replaces cut lines with boundary
    lines so the reduced network keeps its boundary injections and stays solvable.
    """
    n_before = len(network.get_voltage_levels())
    home_countries = _as_country_list(home_countries)
    keep = voltage_levels_to_keep(network, home_countries=home_countries, n_hops=n_hops)
    network.reduce_by_ids(ids=keep, with_boundary_lines=with_boundary_lines)
    n_after = len(network.get_voltage_levels())
    stats = {"n_hops": n_hops, "home_countries": home_countries,
             "vl_before": n_before, "vl_kept": len(keep), "vl_after": n_after}
    logger.info("network reduction around %s border (n_hops=%d): %d -> %d voltage levels (kept %d)",
                "/".join(home_countries), n_hops, n_before, n_after, len(keep))
    return stats

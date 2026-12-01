# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Which elements the objective monitors, chosen once when an instance is built: by default every bus of
the non-fictitious voltage levels, and the connected branches between them with their permanent current
limits. Three optional filters narrow the voltage levels, all off by default: ``min_nominal_v`` (keep the
voltage levels above a nominal voltage), ``countries`` (keep only the substations of these countries) and
``exclude_voltage_level_id_regex`` (drop the voltage levels whose id matches, e.g. an operator's naming
convention for equivalent nodes). A branch touching a voltage level that carries a large border-reduction
injection (:mod:`.fictitious`) is split off as excluded: monitored for reports, kept out of the score."""
import logging
from collections.abc import Sequence
from typing import NamedTuple

import pandas as pd
import pypowsybl.network as pn

logger = logging.getLogger("tensio")

#: The ``loss`` config keys that steer the selection (not the objective's weights).
SELECTION_KEYS = ("min_nominal_v", "countries", "exclude_voltage_level_id_regex",
                  "exclude_branches_near_fictitious_injection", "fictitious_p0_threshold", "fictitious_q0_threshold")


class MonitoredElements(NamedTuple):
    """The selected tables: branches with ``permanent_limit_1`` / ``_2``, buses with their voltage limits."""
    lines: pd.DataFrame
    twt: pd.DataFrame
    buses: pd.DataFrame
    lines_excluded: pd.DataFrame
    twt_excluded: pd.DataFrame


def select_monitored_elements(
    network: pn.Network, *, min_nominal_v: float = 0.0, countries: Sequence[str] | None = None,
    exclude_voltage_level_id_regex: str | None = None, exclude_branches_near_fictitious_injection: bool = True,
    fictitious_p0_threshold: float = 10.0, fictitious_q0_threshold: float = 10.0,
) -> MonitoredElements:
    """The elements the objective monitors on *network* (see the module docstring).

    :param min_nominal_v: Minimum nominal voltage (kV) a voltage level must exceed to be monitored. The
        default, 0, keeps every voltage level.
    :param countries: Keep only the substations whose ``country`` is one of these (ISO codes as pypowsybl
        reports them, e.g. ``["FR"]``); a substation without a country is then dropped. ``None`` = no
        country filter. On a network reduced to its border (:func:`tensio.reduction.reduce_to_border`),
        give the same countries here so the foreign neighbourhood is simulated but not monitored.
    :param exclude_voltage_level_id_regex: Drop the voltage levels whose id matches this regular expression
        (:func:`re.match`, i.e. anchored at the start), e.g. ``"^[.Z0-9]"``. ``None`` = no id filter.
    :param exclude_branches_near_fictitious_injection: Split off, as excluded, the branches touching a
        voltage level whose fictitious injection exceeds *fictitious_p0_threshold* MW or
        *fictitious_q0_threshold* MVar.
    """
    min_nominal_v = float(min_nominal_v)
    fictitious_p0_threshold, fictitious_q0_threshold = float(fictitious_p0_threshold), float(fictitious_q0_threshold)

    # Identify optimizable substations.
    subs = network.get_substations(attributes=["fictitious", "country"])
    if countries is not None:
        if isinstance(countries, str):  # a bare "FR" would otherwise be read as the countries "F" and "R"
            countries = [countries]
        subs = subs[subs.country.isin(list(countries))]
    subs = subs[~subs.fictitious]

    # Identify optimizable voltage levels.
    vls = network.get_voltage_levels(
        attributes=["substation_id", "nominal_v", "high_voltage_limit", "low_voltage_limit", "fictitious"]
    )
    vls = vls[vls.substation_id.isin(subs.index)]
    if exclude_voltage_level_id_regex:
        vls = vls[~vls.index.str.match(exclude_voltage_level_id_regex)]
    vls = vls[vls.nominal_v > min_nominal_v]  # keep only VLs above the configured minimum (kV)
    vls = vls[~vls.fictitious]

    # Get thermal limits.
    lim = network.get_loading_limits().reset_index().set_index("element_id")
    lim1 = lim[(lim.name == "permanent_limit") & (lim.side == "ONE")]
    lim1 = lim1.rename(columns={"value": "permanent_limit_1"})
    lim2 = lim[(lim.name == "permanent_limit") & (lim.side == "TWO")]
    lim2 = lim2.rename(columns={"value": "permanent_limit_2"})

    # Branches fed by a large equivalent injection are SPLIT OFF rather than dropped: their loading is an
    # artifact of the border reduction, so the levers must not chase it (the descent would burn steps, and
    # real actions, on a current the real grid does not carry) — but the overload is still real information
    # about the case, so it stays reportable via *_excluded and is only kept out of the score/gradient.
    tainted: dict = {}
    if exclude_branches_near_fictitious_injection:
        from .fictitious import tainted_voltage_levels
        tainted = tainted_voltage_levels(network, fictitious_p0_threshold, fictitious_q0_threshold)
        if tainted:
            logger.info("objective: %d voltage level(s) carry a fictitious injection over "
                        "%.1f MW / %.1f MVar; branches touching them are monitored but not optimised",
                        len(tainted), fictitious_p0_threshold, fictitious_q0_threshold)

    def branches(getter) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(optimised, excluded) connected, non-fictitious branches between optimised voltage levels, with
        their permanent limits; excluded = touches a tainted voltage level at either end."""
        df = getter(attributes=["voltage_level1_id", "voltage_level2_id", "fictitious", "connected1", "connected2"])
        df = df[df.voltage_level1_id.isin(vls.index) & df.voltage_level2_id.isin(vls.index)
                & ~df.fictitious & df.connected1 & df.connected2]
        df = pd.merge(df, lim1, how="left", left_index=True, right_index=True, suffixes=(None, "_"))
        df = pd.merge(df, lim2, how="left", left_index=True, right_index=True, suffixes=(None, "_"))
        hit = df.voltage_level1_id.isin(tainted) | df.voltage_level2_id.isin(tainted)
        cols = ["permanent_limit_1", "permanent_limit_2"]
        return df[~hit][cols], df[hit][cols]

    lines_to_optimize, lines_excluded = branches(network.get_lines)
    twt_to_optimize, twt_excluded = branches(network.get_2_windings_transformers)

    # Identify optimizable buses.
    buses = network.get_buses(attributes=["voltage_level_id", "fictitious"])
    buses = buses[buses.voltage_level_id.isin(vls.index)]
    buses = buses[~buses.fictitious]
    buses = pd.merge(buses, vls, how="left", left_on="voltage_level_id", right_index=True, suffixes=(None, "_"))
    buses_to_optimize = buses[["high_voltage_limit", "low_voltage_limit"]]

    return MonitoredElements(lines_to_optimize, twt_to_optimize, buses_to_optimize, lines_excluded, twt_excluded)

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The selection of the loss: which elements it monitors, chosen once when an instance is built: by default every bus of
the non-fictitious voltage levels, and the connected branches between them with their permanent current
limits. Three optional filters narrow the voltage levels, all off by default: ``min_nominal_v`` (keep the
voltage levels above a nominal voltage), ``countries`` (keep only the substations of these countries) and
``exclude_voltage_level_id_regex`` (drop the voltage levels whose id matches, e.g. an operator's naming
convention for equivalent nodes). A branch touching a voltage level that carries a large border-reduction
injection (:mod:`.fictitious`) is split off as excluded: monitored for reports, kept out of the score.

:class:`LossSelection` is how a problem is told which ones: the filters above, or explicit lists."""
import logging
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from typing import NamedTuple

import pandas as pd
import pypowsybl.network as pn

logger = logging.getLogger("tensio")

class MonitoredElements(NamedTuple):
    """The selected tables: branches with ``permanent_limit_1`` / ``_2``, buses with their voltage limits.
    The ``*_to_optimize`` ones enter the score; the ``*_excluded`` ones are monitored for reports only."""
    lines_to_optimize: pd.DataFrame
    twt_to_optimize: pd.DataFrame
    bus_to_optimize: pd.DataFrame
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


@dataclass(frozen=True, eq=False)
class LossSelection:
    """Which elements the loss optimises: the half of its description that is fixed when the problem is
    created and stays with it. The other half, :class:`~tensio.process.objective.loss.parameters.LossParameters`,
    is what a run may still change. It reads straight from a config section:
    ``LossSelection(**cfg.loss.selection)``.

    ``LossSelection()`` optimises every line, two-winding transformer and bus of the network.

    :param lines_to_optimize: The lines the score optimises. ``None`` = every line of the network the
        filters below keep (:func:`select_monitored_elements`); or a list of line ids; or the table itself,
        indexed by line id with ``permanent_limit_1`` / ``permanent_limit_2``.
    :param twt_to_optimize: The same for the two-winding transformers.
    :param bus_to_optimize: The same for the buses (bus-view ids); as a table, indexed by bus id with
        ``low_voltage_limit`` / ``high_voltage_limit``.
    :param lines_excluded: Lines monitored but NOT optimised: reported by
        :mod:`tensio.process.objective.loss.metrics`, absent from every score term and from the sensitivity
        factor matrix. ``None`` = the ones the filters split off when *lines_to_optimize* is ``None``,
        nothing otherwise.
    :param twt_excluded: The same for the two-winding transformers.
    :param min_nominal_v: Filter: keep the voltage levels whose nominal voltage (kV) exceeds this. 0 = all.
    :param countries: Filter: keep only the substations of these countries (ISO codes as pypowsybl reports
        them). ``None`` = all.
    :param exclude_voltage_level_id_regex: Filter: drop the voltage levels whose id matches this regular
        expression, e.g. an operator's naming convention for equivalent nodes. ``None`` = none.
    :param exclude_branches_near_fictitious_injection: Keep out of the score, but still report (the
        ``*_excluded`` tables), a REAL branch whose end voltage level carries a large fictitious injection:
        the current it carries was invented by a network reduction.
    :param fictitious_p0_threshold: MW of fictitious injection above which a voltage level counts.
    :param fictitious_q0_threshold: MVar, likewise (either one is enough).

    The filters only narrow what ``None`` means; an explicit list or table is taken as given.
    """

    lines_to_optimize: pd.DataFrame | Sequence[str] | None = None
    twt_to_optimize: pd.DataFrame | Sequence[str] | None = None
    bus_to_optimize: pd.DataFrame | Sequence[str] | None = None
    lines_excluded: pd.DataFrame | None = None
    twt_excluded: pd.DataFrame | None = None
    _: KW_ONLY
    min_nominal_v: float = 0.0
    countries: Sequence[str] | None = None
    exclude_voltage_level_id_regex: str | None = None
    exclude_branches_near_fictitious_injection: bool = True
    fictitious_p0_threshold: float = 10.0
    fictitious_q0_threshold: float = 10.0

    def __post_init__(self) -> None:
        if self.countries is not None:  # plain data, whatever sequence a config gave; a bare "FR" is one country
            countries = [self.countries] if isinstance(self.countries, str) else [str(c) for c in self.countries]
            object.__setattr__(self, "countries", countries)

    def filters(self) -> dict:
        """The keyword arguments of :func:`select_monitored_elements`."""
        return {name: getattr(self, name) for name in (
            "min_nominal_v", "countries", "exclude_voltage_level_id_regex",
            "exclude_branches_near_fictitious_injection", "fictitious_p0_threshold", "fictitious_q0_threshold")}

    def select(self, network: pn.Network) -> MonitoredElements:
        """The tables of this selection on *network*: every ``None`` becomes all the network's elements of
        that kind (those the filters keep), every id list the table of those elements; tables pass through.

        :raises KeyError: If a listed id is not a connected, non-fictitious element of *network*.
        """
        optimised = ("lines_to_optimize", "twt_to_optimize", "bus_to_optimize")
        given = {name: getattr(self, name) for name in optimised}
        if any(value is None for value in given.values()):
            default = select_monitored_elements(network, **self.filters())
        if any(value is not None and not isinstance(value, pd.DataFrame) for value in given.values()):
            # What an explicit id may name: everything, the branches the filters split off included.
            every = select_monitored_elements(network, exclude_branches_near_fictitious_injection=False)
        tables = {}
        for name, value in given.items():
            if value is None:
                tables[name] = getattr(default, name)
            elif isinstance(value, pd.DataFrame):
                tables[name] = value
            else:
                ids = [value] if isinstance(value, str) else list(value)
                known = getattr(every, name)
                unknown = [i for i in ids if i not in known.index]
                if unknown:
                    raise KeyError(f"{name}: {unknown} not among the connected, non-fictitious elements of the network")
                tables[name] = known.loc[ids]
        for name, kept in (("lines_excluded", "lines_to_optimize"), ("twt_excluded", "twt_to_optimize")):
            explicit = getattr(self, name)
            if explicit is not None:
                tables[name] = explicit
            else:
                tables[name] = getattr(default, name) if given[kept] is None else tables[kept].iloc[:0]
        return MonitoredElements(**tables)

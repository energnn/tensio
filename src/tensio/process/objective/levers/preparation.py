# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Getting a network ready for its levers: keep the listed shunts and lines the network has, connect the
controllable shunts without changing what they inject, and import the secondary voltage control zones
(:mod:`.svc_importer`). :meth:`Levers.build <tensio.process.Levers.build>` runs it."""
import logging

import pandas as pd
import pypowsybl.network as pn

from .svc_importer import ZONE_COLUMN, SecondaryVoltageControlImporter

logger = logging.getLogger("tensio")

#: The identifier column of each input CSV: the controllable lines (``controllable_lines.csv``), shunt
#: compensators (``controllable_shunts.csv``) and secondary voltage control zones
#: (``secondary_voltage_control_zones.csv``).
LINES_ID_COLUMN = "line_id"
SHUNTS_ID_COLUMN = "shunt_id"
ZONES_ID_COLUMN = ZONE_COLUMN
#: The identifier column of a table of controllable generators.
GENERATORS_ID_COLUMN = "generator_id"


class NetworkPreparationError(Exception):
    """Raised when network preparation fails (e.g. load flow divergence).

    Reintroduced here after preparation/_loadflow.py was removed in the prepare_network rework.
    """


def _with_index(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return *df* indexed by *column*, accepting already-indexed tables."""
    if column in df.columns:
        return df.set_index(column)
    if df.index.name == column:
        return df
    return df.rename_axis(column)


def _keep_existing_rows(df: pd.DataFrame, existing_ids: pd.Index, *, label: str) -> pd.DataFrame:
    """Keep only config rows whose index exists in the network."""
    keep = df.index.isin(existing_ids)
    n_dropped = int((~keep).sum())
    if n_dropped:
        logger.info("Dropping %d/%d %s rows absent from network", n_dropped, len(df), label)
    return df.loc[keep]


def _initialize_shunts(*, network: pn.Network, shunt_ids: pd.Index) -> None:
    """Connect all controllable shunt compensators, preserving each one's PHYSICAL activation.

    The lever acts on ``section_count`` (0 = deactivated), not on ``connected``. Preparation connects every
    controllable shunt (so it is controllable) but must keep the *physical contribution* identical:
      * a **connected** shunt keeps its ``section_count`` exactly (0 = deactivated, 1 = active, or a partial
        multi-section count);
      * a **disconnected** shunt contributes nothing, so once connected it gets ``section_count = 0`` — else
        connecting it would silently activate its sections.
    The old code set ``section_count = int(connected)``, which reactivated deactivated (connected) shunts and
    flattened multi-section ones to 1 — rewriting the situation's shunt state (and its violations / target).
    """
    elements = network.get_shunt_compensators(
        id=shunt_ids,
        attributes=["connected", "section_count", "max_section_count", "voltage_level_id", "bus_id"],
    )
    elements["section_count"] = elements["section_count"].where(elements["connected"], 0)
    elements["connected"] = True
    network.update_shunt_compensators(elements[["connected", "section_count"]])


def set_missing_regulated_sides(network: pn.Network) -> None:
    """Give every non-regulating ratio tap changer without a regulated terminal one, on side ``TWO``.

    TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again (1.17.0 per-unit
    regression), along with its calls in :func:`prepare_network` and ``problem_io._read_dir``.

    Since pypowsybl 1.17.0 a per-unit read of a ratio tap changer's ``target_deadband`` / ``regulation_value``
    needs the regulated terminal's nominal voltage and raises ``terminal not found for per unit V`` when there
    is none, so the per-unit graph conversion fails on the whole network. A non-regulating tap changer has no
    target, so the side only gives the per-unit read a terminal: the load flow is unchanged.
    """
    tap_changers = network.get_ratio_tap_changers(attributes=["regulating", "regulated_side"])
    missing = tap_changers.index[~tap_changers["regulating"] & (tap_changers["regulated_side"].fillna("") == "")]
    if len(missing):
        logger.debug("Setting regulated side TWO on %d non-regulating ratio tap changer(s)", len(missing))
        network.update_ratio_tap_changers(pd.DataFrame({"regulated_side": "TWO"}, index=missing))


def existing_zones(network: pn.Network) -> pd.DataFrame:
    """The secondary voltage control zones *network* carries, an empty table when it has no such extension
    (pypowsybl raises then, and refuses to create an extension without a zone)."""
    try:
        return network.get_extensions("secondaryVoltageControl", "zones")
    except Exception:  # noqa: BLE001 - no secondaryVoltageControl extension on this network
        return pd.DataFrame({"target_v": pd.Series(dtype=float), "bus_ids": pd.Series(dtype=str)}).rename_axis("name")


def secondary_voltage_control_units(network: pn.Network) -> pd.DataFrame:
    """The units of the secondary voltage control zones *network* carries (``participate``, ``zone_name``),
    an empty table when it has no such extension."""
    try:
        return network.get_extensions("secondaryVoltageControl", "units")
    except Exception:  # noqa: BLE001 - no secondaryVoltageControl extension on this network
        return pd.DataFrame({"participate": pd.Series(dtype=bool), "zone_name": pd.Series(dtype=str)}).rename_axis("unit_id")


def prepare_network(
    *, network: pn.Network, secondary_voltage_control_df: pd.DataFrame | None, shunts_df: pd.DataFrame,
    lines_df: pd.DataFrame
) -> tuple[pn.Network, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare a network for voltage management: index each input table by its identifier column, keep the
    shunts and lines the network has, connect the controllable shunts, give the non-regulating ratio tap
    changers a regulated side (:func:`set_missing_regulated_sides`) and import the secondary voltage
    control zones, kept when the network accepted them. With ``secondary_voltage_control_df=None`` nothing
    is imported and the zones are the ones the network already carries (none without the extension).
    Returns ``(network, zones, shunts, lines)``."""
    shunts = _keep_existing_rows(_with_index(shunts_df, SHUNTS_ID_COLUMN), network.get_shunt_compensators().index,
                                 label="controllable shunts")
    lines = _keep_existing_rows(_with_index(lines_df, LINES_ID_COLUMN), network.get_lines().index,
                                label="controllable lines")

    _initialize_shunts(network=network, shunt_ids=shunts.index)
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again (1.17.0 per-unit regression).
    set_missing_regulated_sides(network)
    if secondary_voltage_control_df is None:
        zone_ids = existing_zones(network).index
        return network, pd.DataFrame(index=pd.Index(zone_ids, name=ZONES_ID_COLUMN)), shunts, lines

    zones = _with_index(secondary_voltage_control_df, ZONES_ID_COLUMN)
    SecondaryVoltageControlImporter(zones.reset_index()).import_to(network)
    zone_ids = existing_zones(network).index
    return network, zones.loc[zones.index.isin(zone_ids)], shunts, lines

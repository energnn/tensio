# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Secondary voltage control importer for pypowsybl networks.

This is a Python port of the stripped Java ``SecondaryVoltageControlImporter``:
it creates the IIDM secondary-voltage-control extension from the zones CSV (``secondary_voltage_control_zones.csv``) as-is
and leaves OLF responsible for filtering or fixing invalid controls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Self

import pandas as pd
import pypowsybl.network as pn

#: The zones CSV's columns: the zone, its pilot voltage level, and the generators the zone controls that are
#: enabled / disabled.
ZONE_COLUMN = "zone_name"
VOLTAGE_LEVEL_COLUMN = "voltage_level_id"
ACTIVE_UNITS_COLUMN = "active_units"
INACTIVE_UNITS_COLUMN = "inactive_units"

__all__ = [
    "ImportResult",
    "SecondaryVoltageControlImporter",
    "add_secondary_voltage_control",
    "add_secondary_voltage_control_from_dataframe",
]


@dataclass
class ImportResult:
    zone_count: int
    unit_count: int
    participating_unit_count: int
    skipped_zones: list[str] = field(default_factory=list)
    skipped_units: list[str] = field(default_factory=list)


class SecondaryVoltageControlImporter:
    """Import the secondary voltage control zones into a pypowsybl network.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = self._normalize_dataframe(df, source="zones dataframe")

    @classmethod
    def from_csv(cls, csv: str | Path) -> Self:
        return cls(pd.read_csv(csv, sep=";", dtype=str))

    def import_to(self, network: pn.Network) -> ImportResult:
        zones = self._build_zones(self._df)

        skipped_zones: list[str] = []
        zone_records: list[dict] = []
        unit_records: list[dict] = []

        for zone_name, zone in zones.items():
            pilot = self._find_pilot(network, zone["voltage_level_id"])
            if pilot is None or not zone["units"]:
                skipped_zones.append(zone_name)
                continue
            has_participating = any(zone["units"].values())
            target_v = pilot["pilot_v"] if has_participating else pilot["nominal_v"]
            zone_records.append({"name": zone_name, "target_v": float(target_v), "bus_ids": pilot["bus_ids"]})
            for unit_id, participate in zone["units"].items():
                unit_records.append({"unit_id": unit_id, "participate": participate, "zone_name": zone_name})

        try:
            network.remove_extensions("secondaryVoltageControl", network.id)
        except Exception:  # noqa: BLE001 - extension may be absent on freshly loaded networks
            pass

        if zone_records:
            zones_df = pd.DataFrame.from_records(zone_records).set_index("name")
            units_df = pd.DataFrame.from_records(unit_records).set_index("unit_id")
            network.create_extensions("secondaryVoltageControl", [zones_df, units_df])
            participating = int(units_df["participate"].sum())
            return ImportResult(len(zones_df), len(units_df), participating, skipped_zones, [])

        network.create_extensions(
            "secondaryVoltageControl",
            [
                pd.DataFrame(columns=["target_v", "bus_ids"]).rename_axis("name"),
                pd.DataFrame(columns=["participate", "zone_name"]).rename_axis("unit_id"),
            ],
        )
        return ImportResult(0, 0, 0, skipped_zones, [])

    @staticmethod
    def _normalize_dataframe(df: pd.DataFrame, *, source: str) -> pd.DataFrame:
        df = df.fillna("").astype(str)
        required = [ZONE_COLUMN, VOLTAGE_LEVEL_COLUMN, ACTIVE_UNITS_COLUMN, INACTIVE_UNITS_COLUMN]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"Missing column(s) {missing} in {source}")

        def split_ids(value: str) -> list[str]:
            return [unit_id.strip() for unit_id in value.split(",") if unit_id.strip()]

        df = df[df[ZONE_COLUMN].str.strip().ne("") & df[VOLTAGE_LEVEL_COLUMN].str.strip().ne("")].copy()
        return pd.DataFrame(
            {
                "zone_name": df[ZONE_COLUMN].str.strip(),
                "voltage_level_id": df[VOLTAGE_LEVEL_COLUMN].str.strip(),
                "active_units": df[ACTIVE_UNITS_COLUMN].map(split_ids),
                "inactive_units": df[INACTIVE_UNITS_COLUMN].map(split_ids),
            }
        )

    @staticmethod
    def _build_zones(rows: pd.DataFrame) -> dict[str, dict]:
        zones: dict[str, dict] = {}
        for row in rows.itertuples(index=False):
            zone = zones.setdefault(
                row.zone_name,
                {"voltage_level_id": row.voltage_level_id, "units": {}},
            )
            for unit_id in row.active_units:
                zone["units"][unit_id] = True
            for unit_id in row.inactive_units:
                zone["units"][unit_id] = False
        return zones

    @staticmethod
    def _find_pilot(network: pn.Network, voltage_level_id: str) -> Optional[dict]:
        voltage_levels = network.get_voltage_levels()
        if voltage_level_id not in voltage_levels.index:
            return None
        nominal_v = float(voltage_levels.at[voltage_level_id, "nominal_v"])

        bbs = network.get_busbar_sections()
        if not bbs.empty and "voltage_level_id" in bbs.columns:
            vl_bbs = bbs[bbs["voltage_level_id"] == voltage_level_id]
            if not vl_bbs.empty:
                energized = vl_bbs[vl_bbs["connected"].fillna(False) & vl_bbs["v"].gt(0)]
                chosen = energized.iloc[0] if not energized.empty else vl_bbs.iloc[0]
                target_v = chosen["v"] if pd.notna(chosen["v"]) and chosen["v"] > 0 else nominal_v
                return {"bus_ids": chosen.name, "pilot_v": float(target_v), "nominal_v": nominal_v}

        buses = network.get_buses()
        if not buses.empty and "voltage_level_id" in buses.columns:
            vl_buses = buses[buses["voltage_level_id"] == voltage_level_id]
            if not vl_buses.empty:
                energized = vl_buses[vl_buses["v_mag"].gt(0)]
                chosen = energized.iloc[0] if not energized.empty else vl_buses.iloc[0]
                target_v = chosen["v_mag"] if pd.notna(chosen["v_mag"]) and chosen["v_mag"] > 0 else nominal_v
                return {"bus_ids": chosen.name, "pilot_v": float(target_v), "nominal_v": nominal_v}

        return None


def add_secondary_voltage_control(
    network: pn.Network,
    csv: str | Path,
) -> ImportResult:
    return SecondaryVoltageControlImporter.from_csv(csv).import_to(network)


def add_secondary_voltage_control_from_dataframe(
    network: pn.Network,
    df: pd.DataFrame,
) -> ImportResult:
    return SecondaryVoltageControlImporter(df).import_to(network)

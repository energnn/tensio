# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
from typing import Sequence

import pandas as pd
import pypowsybl.network as pn
from pypowsybl_to_energnn import (
    Batteries,
    Buses,
    DanglingLines,
    Generators,
    HvdcLines,
    LccConverterStations,
    Lines,
    Loads,
    PypowsyblConverter,
    PypowsyblElements,
    SecondaryVoltageControlUnits,
    SecondaryVoltageControlZones,
    ShuntCompensators,
    StaticVarCompensators,
    TwoWindingsTransformers,
    VscConverterStations,
)


class ControllableShuntCompensators(PypowsyblElements):
    """Shunts opened to the tertiary control, one hyper-edge per controllable shunt.

    The ``shunt_id`` port carries the shunt's own id, landing on the ``id`` address
    published by :class:`ShuntCompensators`.
    """

    def __init__(self, ports: Sequence[str] = ("shunt_id",), features: Sequence[str] | None = None):
        super().__init__(ports=ports, features=features)

    def build_table(self, network: pn.Network, *, controllable_shunts: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return controllable_shunts.reset_index()[["id"]].rename(columns={"id": "shunt_id"})


class ControllableLines(PypowsyblElements):
    """Lines opened to the tertiary control, one hyper-edge per controllable line.

    The ``line_id`` port carries the line's own id, landing on the ``id`` address
    published by :class:`Lines`.
    """

    def __init__(self, ports: Sequence[str] = ("line_id",), features: Sequence[str] | None = None):
        super().__init__(ports=ports, features=features)

    def build_table(self, network: pn.Network, *, controllable_lines: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return controllable_lines.reset_index()[["id"]].rename(columns={"id": "line_id"})


class ControllableZones(PypowsyblElements):
    """Secondary voltage control zones opened to the tertiary control, one hyper-edge per controllable zone.

    The ``zone_name`` port carries the zone's name, landing on the ``name`` address
    published by :class:`SecondaryVoltageControlZones`.
    """

    def __init__(self, ports: Sequence[str] = ("zone_name",), features: Sequence[str] | None = None):
        super().__init__(ports=ports, features=features)

    def build_table(self, network: pn.Network, *, controllable_zones: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return controllable_zones.reset_index()[["name"]].rename(columns={"name": "zone_name"})


class ControllableGenerators(PypowsyblElements):
    """Generators whose voltage setpoint is opened to the tertiary control, one hyper-edge per generator.

    The ``generator_id`` port carries the generator's own id, landing on the ``id`` address
    published by :class:`Generators`.
    """

    def __init__(self, ports: Sequence[str] = ("generator_id",), features: Sequence[str] | None = None):
        super().__init__(ports=ports, features=features)

    def build_table(self, network: pn.Network, *, controllable_generators: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return controllable_generators.reset_index()[["id"]].rename(columns={"id": "generator_id"})


CONVERTER_CONFIG = {
    "batteries": Batteries(
        ports=("bus_id",),
        features=Batteries.AC_LOAD_FLOW_INPUT_FEATURES + Batteries.AC_LOAD_FLOW_OUTPUT_FEATURES,
    ),  # TODO: batteries also regulate voltage
    "buses": Buses(
        ports=("id",),
        features=("v_mag", "connected_component", "synchronous_component", "fictitious"),
        voltage_level_features=("nominal_v", "high_voltage_limit", "low_voltage_limit"),
        substation_features=("country",),
    ),
    "dangling_lines": DanglingLines(
        ports=("bus_id",),
        features=DanglingLines.AC_LOAD_FLOW_INPUT_FEATURES + DanglingLines.AC_LOAD_FLOW_OUTPUT_FEATURES,
        operational_limit_features=("current_limit", "has_current_limit"),
    ),
    "generators": Generators(
        ports=(
            "id",  # Secondary voltage control units and controllable_generators connect to generators through their id
            "bus_id",
            "regulated_bus_id",
        ),
        features=Generators.AC_LOAD_FLOW_INPUT_FEATURES + Generators.AC_LOAD_FLOW_OUTPUT_FEATURES,
        active_power_control_features=Generators.ACTIVE_POWER_CONTROL_FEATURES,
    ),
    "hvdc_lines": HvdcLines(
        ports=(
            "converter_station1_id",
            "converter_station2_id",
        ),
        features=HvdcLines.AC_LOAD_FLOW_INPUT_FEATURES,
        hvdc_angle_droop_active_power_control_features=HvdcLines.HVDC_ANGLE_DROOP_ACTIVE_POWER_CONTROL_FEATURES,
        hvdc_operator_active_power_range_features=HvdcLines.HVDC_OPERATOR_ACTIVE_POWER_RANGE_FEATURES,
    ),
    "lcc_converter_stations": LccConverterStations(
        ports=(
            "id",
            "bus_id",
        ),
        features=LccConverterStations.AC_LOAD_FLOW_INPUT_FEATURES + LccConverterStations.AC_LOAD_FLOW_OUTPUT_FEATURES,
    ),
    "vsc_converter_stations": VscConverterStations(
        ports=(
            "id",
            "bus_id",
            "regulated_bus_id",
        ),
        features=VscConverterStations.AC_LOAD_FLOW_INPUT_FEATURES + VscConverterStations.AC_LOAD_FLOW_OUTPUT_FEATURES,
    ),
    "lines": Lines(
        ports=(
            "id",  # Lines can be connected to controllable_lines knob
            "bus1_id",
            "bus2_id",
        ),
        features=Lines.AC_LOAD_FLOW_INPUT_FEATURES + Lines.AC_LOAD_FLOW_OUTPUT_FEATURES,
        operational_limit_features=("current_limit1", "current_limit2", "has_current_limit1", "has_current_limit2"),
    ),
    "loads": Loads(
        ports=("bus_id",),
        features=Loads.AC_LOAD_FLOW_INPUT_FEATURES + Loads.AC_LOAD_FLOW_OUTPUT_FEATURES,
    ),
    "secondary_voltage_control_units": SecondaryVoltageControlUnits(
        ports=("zone_name", "unit_id"), features=("participate",)
    ),
    "secondary_voltage_control_zones": SecondaryVoltageControlZones(
        ports=("name", "pilot_bus_id"), features=("target_v",)
    ),
    "shunts": ShuntCompensators(
        ports=("id", "bus_id"),  # Some shunts are controllable
        features=ShuntCompensators.AC_LOAD_FLOW_INPUT_FEATURES + ShuntCompensators.AC_LOAD_FLOW_OUTPUT_FEATURES,
    ),
    "static_var_compensators": StaticVarCompensators(
        ports=("bus_id", "regulated_bus_id"),
        features=StaticVarCompensators.AC_LOAD_FLOW_INPUT_FEATURES + StaticVarCompensators.AC_LOAD_FLOW_OUTPUT_FEATURES,
        standby_automaton_features=StaticVarCompensators.STANDBY_AUTOMATON_FEATURES,
    ),
    "two_windings_transformers": TwoWindingsTransformers(
        ports=("bus1_id", "bus2_id"),
        features=TwoWindingsTransformers.AC_LOAD_FLOW_INPUT_FEATURES + TwoWindingsTransformers.AC_LOAD_FLOW_OUTPUT_FEATURES,
        ratio_tap_changer_features=TwoWindingsTransformers.RATIO_TAP_CHANGER_FEATURES,
        phase_tap_changer_features=TwoWindingsTransformers.PHASE_TAP_CHANGER_FEATURES,
        operational_limit_features=("current_limit1", "current_limit2", "has_current_limit1", "has_current_limit2"),
    ),
    # The decision-side hyper-edge sets: names must match TensioOutputStructure and the keys
    # read by TensioProcess._inject_decision.
    "controllable_shunts": ControllableShuntCompensators(),
    "controllable_lines": ControllableLines(),
    "controllable_secondary_voltage_control_zones": ControllableZones(),
    "controllable_generators": ControllableGenerators(),
}

# Single shared converter instance. per_unit=True: context graphs carry per-united values.
# Mind the side effect: conversion switches the caller's network to per-unit mode — the
# process restores physical units right after (the objective function and the decision
# injections read and write the network in physical units).
TENSIO_INPUT_CONVERTER = PypowsyblConverter(CONVERTER_CONFIG, per_unit=True)
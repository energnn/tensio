# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Secondary voltage control zone lever family."""
import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet
from pypowsybl.sensitivity import SensitivityVariableType

from .binary import decision_delta
from .parameters import ContinuousLeverParameters, LeverParameters
from .preparation import existing_zones


class ControllableSecondaryVoltageControlZones:
    """Secondary voltage control zones, continuous: ``target_v ← target_v·init_factor + δ·delta_factor``
    (kV per unit of δ; 0 freezes the family). The gradient is linear in δ:
    ``beta·delta_factor·d(score)/d(target_v)``. ``parameters`` holds the three
    (:class:`~tensio.process.objective.levers.parameters.ContinuousLeverParameters`)."""

    name = "zones"
    key = "controllable_secondary_voltage_control_zones"
    decision_feature = "delta_target_v"
    variable_type = SensitivityVariableType.SVC_PILOT_POINT_TARGET_VOLTAGE
    binary = False
    metric_features = ("setpoint_v", "delta_v")

    def __init__(self, df: pd.DataFrame, parameters: ContinuousLeverParameters | None = None,
                 pilot_nominal_v: np.ndarray | None = None) -> None:
        self.df = df
        self.parameters = getattr(LeverParameters(), self.name) if parameters is None else parameters
        self.pilot_nominal_v = (np.full(len(df), np.nan) if pilot_nominal_v is None
                                else np.asarray(pilot_nominal_v, dtype=float))

    @classmethod
    def build(cls, network: pn.Network,
              secondary_voltage_control_df: pd.DataFrame) -> "ControllableSecondaryVoltageControlZones":
        """Build from a network and the index of *secondary_voltage_control_df* (which zones to control)."""
        zones = cls(df=existing_zones(network).loc[secondary_voltage_control_df.index.to_list()])
        zones.pilot_nominal_v = zones.nominal_voltages(network)
        return zones

    def voltage_level_ids(self, network: pn.Network) -> list:
        """Each zone's pilot voltage level (the extension stores the pilot busbar section in ``bus_ids``),
        None when it does not resolve."""
        if "bus_ids" not in self.df.columns:
            return [None] * len(self.df)
        bbs_vl = network.get_busbar_sections(attributes=["voltage_level_id"])["voltage_level_id"]
        return [bbs_vl.get(pilot) for pilot in self.df["bus_ids"]]

    def nominal_voltages(self, network: pn.Network) -> np.ndarray:
        """Nominal voltage of each zone's pilot, NaN when it does not resolve."""
        nominal_v = network.get_voltage_levels(attributes=["nominal_v"])["nominal_v"]
        return np.asarray([nominal_v.get(vl, np.nan) if isinstance(vl, str) else np.nan
                           for vl in self.voltage_level_ids(network)], dtype=float)

    def baseline_target_v(self) -> np.ndarray:
        return self.df["target_v"].to_numpy() * self.parameters.init_factor

    def target_v(self, decision: HyperEdgeSet) -> np.ndarray:
        """Absolute zone target voltage (kV) under *decision*."""
        return self.baseline_target_v() + decision_delta(decision) * self.parameters.delta_factor

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """The target-voltage shift (kV) from the δ=0 baseline: a continuous lever has no threshold, 0 is
        unchanged, on the same axes as the binary logits."""
        return decision_delta(decision) * self.parameters.delta_factor

    def inject_decision(self, decision: HyperEdgeSet, network: pn.Network) -> None:
        if self.df.empty:  # nothing to set, and the network may carry no secondary voltage control at all
            return
        df = pd.DataFrame({"target_v": self.target_v(decision)}, index=pd.Index(self.df.index, name="name"))
        network.update_extensions("secondaryVoltageControl", df, "zones")

    def metric_values(self, decision: HyperEdgeSet) -> dict:
        return {"binary": False, "features": {"setpoint_v": self.target_v(decision),
                                              "delta_v": self.activation_logit(decision)},
                "nominal_v": self.pilot_nominal_v.copy()}

    def relaxation(self, network: pn.Network) -> dict:
        return dict(binary=False, z0=self.baseline_target_v(), factor=self.parameters.delta_factor,
                    scale=None, beta=self.parameters.beta)

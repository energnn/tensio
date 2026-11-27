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
from omegaconf import DictConfig
from pypowsybl.sensitivity import SensitivityVariableType

from .binary import decision_delta


class ControllableSecondaryVoltageControlZones:
    """Secondary voltage control zones, continuous: ``target_v ← target_v·init_svc_zones_factor +
    δ·delta_svc_zones_factor`` (kV per unit of δ; 0 freezes the family). The gradient is linear in δ:
    ``beta·delta_svc_zones_factor·d(score)/d(target_v)``."""

    name = "svc"
    key = "controllable_secondary_voltage_control_zones"
    decision_feature = "delta_target_v"
    variable_type = SensitivityVariableType.SVC_PILOT_POINT_TARGET_VOLTAGE
    binary = False
    metric_features = ("setpoint_v", "delta_v")

    def __init__(self, df: pd.DataFrame, init_svc_zones_factor: float = 1.0, delta_svc_zones_factor: float = 1.0,
                 beta: float = 1.0, pilot_nominal_v: np.ndarray | None = None) -> None:
        self.df = df
        self.init_svc_zones_factor = init_svc_zones_factor
        self.delta_svc_zones_factor = delta_svc_zones_factor
        self.beta = beta
        self.pilot_nominal_v = (np.full(len(df), np.nan) if pilot_nominal_v is None
                                else np.asarray(pilot_nominal_v, dtype=float))

    @classmethod
    def build(cls, network: pn.Network, secondary_voltage_control_df: pd.DataFrame,
              cfg: DictConfig) -> "ControllableSecondaryVoltageControlZones":
        """Build from a network and the zones CSV index (which zones to control)."""
        extension = network.get_extensions("secondaryVoltageControl", "zones")
        zones = cls(df=extension.loc[secondary_voltage_control_df.index.to_list()], **cfg)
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
        """Zone target voltage (kV) at δ=0: the network's ``target_v`` times ``init_svc_zones_factor``."""
        return self.df["target_v"].to_numpy() * self.init_svc_zones_factor

    def target_v(self, decision: HyperEdgeSet) -> np.ndarray:
        """Absolute zone target voltage (kV) under *decision*."""
        return self.baseline_target_v() + decision_delta(decision) * self.delta_svc_zones_factor

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """The target-voltage shift (kV) from the δ=0 baseline: a continuous lever has no threshold, 0 is
        unchanged, on the same axes as the binary logits."""
        return decision_delta(decision) * self.delta_svc_zones_factor

    def inject_decision(self, decision: HyperEdgeSet, network: pn.Network) -> None:
        """Write each zone's target voltage under *decision* into the ``secondaryVoltageControl`` extension."""
        df = pd.DataFrame({"target_v": self.target_v(decision)}, index=pd.Index(self.df.index, name="name"))
        network.update_extensions("secondaryVoltageControl", df, "zones")

    def metric_values(self, decision: HyperEdgeSet) -> dict:
        """Target voltages and their shift from δ=0 under *decision*, with the pilots' nominal voltages, for the
        lever metrics (:func:`tensio.training.lever_metrics.member_lever_metrics`)."""
        return {"binary": False, "features": {"setpoint_v": self.target_v(decision),
                                              "delta_v": self.activation_logit(decision)},
                "nominal_v": self.pilot_nominal_v.copy()}

    def relaxation(self, network: pn.Network) -> dict:
        """Parameters of the linear relaxation (no switch, no prior) that
        :func:`tensio.process.gradient.relaxation.decision_space_gradient` applies to this family."""
        return dict(binary=False, z0=self.baseline_target_v(), factor=self.delta_svc_zones_factor,
                    scale=None, alpha=0.0, beta=self.beta)

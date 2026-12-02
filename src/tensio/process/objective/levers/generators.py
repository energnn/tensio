# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Generator voltage setpoint lever family."""
import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet
from pypowsybl.sensitivity import SensitivityVariableType

from .binary import decision_delta
from .preparation import secondary_voltage_control_units

logger = logging.getLogger("tensio")


def voltage_regulating_generators(network: pn.Network) -> pd.Index:
    """The generators whose voltage setpoint is a lever of its own: those regulating voltage that no
    secondary voltage control zone drives. A zone overrides the setpoint of the units participating in it,
    which are moved through the zone's target voltage instead."""
    regulating = network.get_generators(attributes=["voltage_regulator_on"])["voltage_regulator_on"]
    units = secondary_voltage_control_units(network)
    return regulating.index[regulating & ~regulating.index.isin(units.index[units["participate"]])]


class ControllableGenerators:
    """Generator voltage setpoints, continuous: ``target_v ← target_v·init_generators_factor +
    δ·delta_generators_factor`` (kV per unit of δ; 0 freezes the family). The gradient is linear in δ:
    ``beta·delta_generators_factor·d(score)/d(target_v)``.

    Generators regulating the same bus share ONE setpoint (the load flow keeps a single target per regulated
    bus), so they move together, by the mean of their deltas, and each gets an equal share of the gradient.

    A setpoint the load flow stops following costs nothing: a generator at a reactive limit (switched to PQ)
    reads a zero gradient until it comes back.

    .. warning::
        The gradient is WRONG next to a secondary voltage control zone. OpenLoadFlow's sensitivity to a
        generator setpoint ignores the secondary voltage control, whose units react to hold their pilot
        voltage: for a generator close to a pilot point the real effect of its setpoint is much smaller than
        this gradient says (overestimated 35 to 68 times on IEEE-118, sometimes with the wrong sign). These
        generators are kept as levers all the same. Away from the zones, and on a network without any, the
        gradient matches finite differences. See
        https://github.com/powsybl/powsybl-open-loadflow/issues/1616.
    """

    name = "generators"
    key = "controllable_generators"
    decision_feature = "delta_target_v"
    variable_type = SensitivityVariableType.BUS_TARGET_VOLTAGE
    binary = False
    metric_features = ("setpoint_v", "delta_v")

    def __init__(self, df: pd.DataFrame, init_generators_factor: float = 1.0, delta_generators_factor: float = 1.0,
                 beta: float = 1.0, nominal_v: np.ndarray | None = None) -> None:
        self.df = df
        self.init_generators_factor = init_generators_factor
        self.delta_generators_factor = delta_generators_factor
        self.beta = beta
        self.nominal_v = np.full(len(df), np.nan) if nominal_v is None else np.asarray(nominal_v, dtype=float)

    @classmethod
    def build(cls, network: pn.Network, generators_df: pd.DataFrame, cfg: Mapping) -> "ControllableGenerators":
        """Build from a network and the controllable-generators table index (which generators to control).

        Drops the listed generators whose setpoint the load flow does not follow: those not regulating
        voltage, and those participating in a secondary voltage control zone, which sets it for them.
        """
        df = network.get_generators(
            attributes=["target_v", "voltage_regulator_on", "regulated_bus_id", "voltage_level_id"]
        ).loc[generators_df.index.to_list()]
        free = df.index.isin(voltage_regulating_generators(network))
        if not free.all():
            logger.info("ControllableGenerators: dropping %d listed generator(s) that do not regulate voltage or "
                        "participate in a secondary voltage control zone", int((~free).sum()))
        df = df[free]
        nominal_v = network.get_voltage_levels(attributes=["nominal_v"])["nominal_v"]
        return cls(df=df, nominal_v=nominal_v.reindex(df["voltage_level_id"]).to_numpy(), **cfg)

    def _groups(self) -> tuple[np.ndarray, np.ndarray]:
        """``(group, size)`` per lever: the generators regulating the same bus, and how many they are. A
        generator whose regulated bus did not resolve stands alone."""
        bus = self.df["regulated_bus_id"].fillna("").to_numpy()
        ids = self.df.index.to_numpy()
        _, group, counts = np.unique(np.where(bus == "", ids, bus).astype(str), return_inverse=True,
                                     return_counts=True)
        return group, counts[group]

    def baseline_target_v(self) -> np.ndarray:
        return self.df["target_v"].to_numpy() * self.init_generators_factor

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """The setpoint shift (kV) from the δ=0 baseline, the mean over the generators regulating the same
        bus: a continuous lever has no threshold, 0 is unchanged, on the same axes as the binary logits."""
        delta = decision_delta(decision).astype(float)
        group, size = self._groups()
        return np.bincount(group, weights=delta, minlength=len(delta))[group] / size * self.delta_generators_factor

    def target_v(self, decision: HyperEdgeSet) -> np.ndarray:
        """Absolute voltage setpoint (kV) under *decision*."""
        return self.baseline_target_v() + self.activation_logit(decision)

    def inject_decision(self, decision: HyperEdgeSet, network: pn.Network) -> None:
        if self.df.empty:
            return
        network.update_generators(pd.DataFrame({"target_v": self.target_v(decision)},
                                               index=pd.Index(self.df.index, name="id")))

    def metric_values(self, decision: HyperEdgeSet) -> dict:
        return {"binary": False, "features": {"setpoint_v": self.target_v(decision),
                                              "delta_v": self.activation_logit(decision)},
                "nominal_v": self.nominal_v.copy()}

    def relaxation(self, network: pn.Network) -> dict:
        # The adjoint gives every generator of a shared regulated bus the bus's whole sensitivity: split it.
        return {"binary": False, "z0": self.baseline_target_v(), "factor": self.delta_generators_factor,
                "scale": 1.0 / self._groups()[1], "alpha": 0.0, "beta": self.beta}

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
    δ·delta_generators_factor·nominal_v``, kept within the voltage limits of the regulated bus.
    ``delta_generators_factor`` is in per-unit of the nominal voltage per unit of δ (0 freezes the family), so
    a step weighs the same on a 20 kV generator and on a 400 kV one. The gradient is linear in δ:
    ``beta·delta_generators_factor·nominal_v·d(score)/d(target_v)``.

    The setpoint stops at the low and high voltage limits of the regulated bus's voltage level (a voltage
    level without limits leaves it free; a setpoint that starts outside them may stay where it is, not move
    further out). At a limit, the gradient that would push it further is zeroed, so the decision does not
    drift beyond what the network follows.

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

    def __init__(self, df: pd.DataFrame, init_generators_factor: float = 1.0, delta_generators_factor: float = 0.01,
                 beta: float = 1.0, nominal_v: np.ndarray | None = None, v_min: np.ndarray | None = None,
                 v_max: np.ndarray | None = None) -> None:
        self.df = df
        self.init_generators_factor = init_generators_factor
        self.delta_generators_factor = delta_generators_factor
        self.beta = beta
        #: Nominal voltage (kV) of each generator's regulated bus; 1 when not given (δ then counts in kV).
        self.nominal_v = np.ones(len(df)) if nominal_v is None else np.asarray(nominal_v, dtype=float)
        #: Voltage limits (kV) of each generator's regulated bus, NaN where the voltage level has none.
        self.v_min = np.full(len(df), np.nan) if v_min is None else np.asarray(v_min, dtype=float)
        self.v_max = np.full(len(df), np.nan) if v_max is None else np.asarray(v_max, dtype=float)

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
        # The setpoint is the voltage of the REGULATED bus: its voltage level gives the nominal voltage and the
        # limits (the generator's own when the regulated bus does not resolve).
        bus_voltage_level = network.get_buses(attributes=["voltage_level_id"])["voltage_level_id"]
        voltage_level = bus_voltage_level.reindex(df["regulated_bus_id"]).to_numpy()
        voltage_level = np.where(pd.isna(voltage_level), df["voltage_level_id"].to_numpy(), voltage_level)
        levels = network.get_voltage_levels(attributes=["nominal_v", "low_voltage_limit", "high_voltage_limit"])
        levels = levels.reindex(voltage_level)
        return cls(df=df, nominal_v=levels["nominal_v"].to_numpy(), v_min=levels["low_voltage_limit"].to_numpy(),
                   v_max=levels["high_voltage_limit"].to_numpy(), **cfg)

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

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(low, high)`` each setpoint stays within (kV): the voltage limits of its regulated bus, opened
        where there is none and widened to the δ=0 setpoint, which a zero decision must reproduce."""
        base = self.baseline_target_v()
        low = getattr(self, "v_min", None)
        high = getattr(self, "v_max", None)
        low = np.full(len(base), -np.inf) if low is None else np.where(np.isnan(low), -np.inf, low)
        high = np.full(len(base), np.inf) if high is None else np.where(np.isnan(high), np.inf, high)
        return np.minimum(low, base), np.maximum(high, base)

    def _free_target_v(self, decision: HyperEdgeSet) -> np.ndarray:
        """The setpoint (kV) *decision* asks for, before the limits: the generators regulating the same bus
        move by the mean of their deltas."""
        delta = decision_delta(decision).astype(float)
        group, size = self._groups()
        shift = np.bincount(group, weights=delta, minlength=len(delta))[group] / size
        return self.baseline_target_v() + shift * self.delta_generators_factor * self.nominal_v

    def target_v(self, decision: HyperEdgeSet) -> np.ndarray:
        """Absolute voltage setpoint (kV) under *decision*."""
        return np.clip(self._free_target_v(decision), *self.bounds())

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """The setpoint shift (kV) from the δ=0 baseline: a continuous lever has no threshold, 0 is unchanged,
        on the same axes as the binary logits."""
        return self.target_v(decision) - self.baseline_target_v()

    def project_gradient(self, decision: HyperEdgeSet, gradient: np.ndarray) -> np.ndarray:
        """*gradient* with the entries zeroed that a descent step (``δ -= lr·gradient``) would use to push a
        setpoint further past the limit it already sits at."""
        low, high = self.bounds()
        free = self._free_target_v(decision)
        rising = -np.asarray(gradient, dtype=float) * self.delta_generators_factor > 0.0
        outward = ((free >= high) & rising) | ((free <= low) & ~rising)
        return np.where(outward, 0.0, gradient)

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
        # A unit of δ is delta_generators_factor·nominal_v kV, and the adjoint gives every generator of a shared
        # regulated bus the bus's whole sensitivity: split it.
        return {"binary": False, "z0": self.baseline_target_v(), "factor": self.delta_generators_factor,
                "scale": self.nominal_v / self._groups()[1], "alpha": 0.0, "beta": self.beta}

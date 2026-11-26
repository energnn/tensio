# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Line lever family."""
import logging

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet
from omegaconf import DictConfig
from pypowsybl.sensitivity import SensitivityVariableType

from .binary import _BinaryLevers

logger = logging.getLogger("tensio")


class ControllableLines(_BinaryLevers):
    """Lines, connected or not: ``z = init_lines_factor + δ·delta_lines_factor``, both ends connected iff
    ``z > 0``. With ``init_lines_factor=1`` and δ=0 every line stays connected."""

    name = "lines"
    key = "controllable_lines"
    decision_feature = "switch_state"
    variable_type = SensitivityVariableType.BRANCH_ADMITTANCE

    def __init__(self, df: pd.DataFrame, init_lines_factor: float = 1.0, delta_lines_factor: float = 1.0,
                 beta: float = 1.0, alpha_reg: float = 0.3) -> None:
        self.df = df
        self.init_lines_factor = init_lines_factor
        self.delta_lines_factor = delta_lines_factor
        self.beta = beta
        self.alpha_reg = alpha_reg

    @classmethod
    def build(cls, network: pn.Network, lines_df: pd.DataFrame, cfg: DictConfig) -> "ControllableLines":
        """Build from a network and the controllable-lines CSV index (which lines to control).

        Drops the listed lines already offline: a line can be switched off during the descent but not back on, and
        the zero-decision injection would otherwise reconnect it, changing the prepared topology.
        """
        df = network.get_lines().loc[lines_df.index.to_list()]
        online = df["connected1"] & df["connected2"]
        if not online.all():
            logger.info("ControllableLines: dropping %d already-offline listed line(s) from the levers "
                        "(a line can be switched off but not back on)", int((~online).sum()))
        return cls(df=df[online], **cfg)

    def baseline_logit(self) -> np.ndarray:
        """``init_lines_factor`` for every line."""
        return np.full(len(self.df), float(self.init_lines_factor))

    @property
    def delta_factor(self) -> float:
        """``delta_lines_factor``."""
        return self.delta_lines_factor

    def switch_scale(self, network: pn.Network) -> np.ndarray:
        """The series admittance ``1/|Z|`` a reconnection spans (0 -> y)."""
        rx = network.get_lines(attributes=["r", "x"]).loc[self.df.index]
        return 1.0 / np.hypot(rx["r"].to_numpy(), rx["x"].to_numpy())

    def inject_decision(self, decision: HyperEdgeSet, network: pn.Network) -> None:
        """Connect both ends of each line whose logit under *decision* is > 0, disconnect the others."""
        on = self.activation_logit(decision) > 0.0
        network.update_lines(df=pd.DataFrame({"connected1": on, "connected2": on},
                                             index=pd.Index(self.df.index, name="id")))

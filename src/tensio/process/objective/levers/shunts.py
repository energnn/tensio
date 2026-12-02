# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Shunt compensator lever family."""
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet
from pypowsybl.sensitivity import SensitivityVariableType

from .binary import _BinaryLevers


class ControllableShunts(_BinaryLevers):
    """Shunt compensators, on/off: ``z = (2·section_count − 1)·init_shunt_factor + δ·delta_shunt_factor``,
    ``section_count ← z > 0``. With ``init_shunt_factor=1`` and δ=0 the initial state is reproduced."""

    name = "shunts"
    key = "controllable_shunts"
    decision_feature = "switch_state"
    variable_type = SensitivityVariableType.SHUNT_COMPENSATOR_SUSCEPTANCE

    def __init__(self, df: pd.DataFrame, init_shunt_factor: float = 1.0, delta_shunt_factor: float = 1.0,
                 beta: float = 1.0, max_logit: float = 3.0, lookahead: float = 0.0):
        self.df = df
        self.lookahead = lookahead
        self.init_shunt_factor = init_shunt_factor
        self.delta_shunt_factor = delta_shunt_factor
        self.beta = beta
        self.max_logit = max_logit

    @classmethod
    def build(cls, network: pn.Network, shunts_df: pd.DataFrame, cfg: Mapping) -> "ControllableShunts":
        """Build from a network and the controllable-shunts CSV index (which shunts to control)."""
        return cls(df=network.get_shunt_compensators().loc[shunts_df.index.to_list()], **cfg)

    def baseline_logit(self) -> np.ndarray:
        return (self.df["section_count"].to_numpy() * 2 - 1) * self.init_shunt_factor

    @property
    def delta_factor(self) -> float:
        return self.delta_shunt_factor

    def switch_scale(self, network: pn.Network) -> np.ndarray:
        """One section's susceptance: injection sets ``section_count`` in {0, 1}."""
        sections = network.get_linear_shunt_compensator_sections(all_attributes=True)
        return sections["b_per_section"][self.df.index].to_numpy()

    def _section_counts(self, decision: HyperEdgeSet) -> pd.DataFrame:
        on = (self.activation_logit(decision) > 0.0).astype(int)
        return pd.DataFrame({"section_count": on}, index=pd.Index(self.df.index, name="id"))

    def inject_decision(self, decision: HyperEdgeSet, network: pn.Network) -> None:
        network.update_shunt_compensators(df=self._section_counts(decision))

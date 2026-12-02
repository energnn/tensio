# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""What the lever families share: the per-lever delta of a decision, and the on/off levers (shunts, lines)
switched on the sign of a logit ``z = z0 + δ·factor``. The gradient (:mod:`tensio.process.objective.levers.relaxation`) relaxes
that switch with a straight-through sigmoid weighted by ``beta``, plus an ``alpha_reg`` prior pulling ``z``
toward 0.
"""
import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet


def decision_delta(decision: HyperEdgeSet) -> np.ndarray:
    """The per-lever deltas of a family's decision, as a 1-D array."""
    return np.asarray(decision.feature_array)[:, 0]


class _BinaryLevers:
    """A family of on/off levers switched on the sign of ``z = baseline_logit + δ·delta_factor``."""

    binary = True
    metric_features = ("logit",)  # the features of metric_values
    df: pd.DataFrame
    beta: float
    alpha_reg: float
    #: Size of the step the gradient looks ahead to tell the levers about to switch
    #: (:func:`tensio.process.objective.gradient.decision_gradient`); 0 turns the look-ahead off.
    lookahead: float = 0.0

    def baseline_logit(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def delta_factor(self) -> float:
        raise NotImplementedError

    def switch_scale(self, network: pn.Network) -> np.ndarray:
        """The physical variable a switch spans (0 when off), per lever."""
        raise NotImplementedError

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """Per-lever logit: on when > 0, so its distance from 0 is how close the lever is to switching."""
        return self.baseline_logit() + decision_delta(decision) * self.delta_factor

    def baseline_activation(self) -> np.ndarray:
        """On/off state at the δ=0 baseline."""
        return self.baseline_logit() > 0.0

    def metric_values(self, decision: HyperEdgeSet) -> dict:
        return {"feature": "logit", "binary": True, "value": self.activation_logit(decision),
                "baseline_active": self.baseline_activation()}

    def relaxation(self, network: pn.Network) -> dict:
        return dict(binary=True, z0=self.baseline_logit(), factor=self.delta_factor,
                    scale=self.switch_scale(network), alpha=self.alpha_reg, beta=self.beta)

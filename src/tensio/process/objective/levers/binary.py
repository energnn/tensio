# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""What the lever families share: the per-lever delta of a decision, and the on/off levers (shunts, lines)
switched on the sign of a logit ``z = z0 + δ·factor``, kept within ``±max_logit``. The gradient
(:mod:`tensio.process.objective.levers.relaxation`) relaxes that switch with a straight-through sigmoid weighted by
``beta``.
"""
import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import HyperEdgeSet


def decision_delta(decision: HyperEdgeSet) -> np.ndarray:
    """The per-lever deltas of a family's decision, as a 1-D array."""
    return np.asarray(decision.feature_array)[:, 0]


class _BinaryLevers:
    """A family of on/off levers switched on the sign of ``z = baseline_logit + δ·delta_factor``.

    The logit stops at ``±max_logit``: the relaxed gradient fades as ``sigmoid'(z)``, so a logit left to drift
    would take ever longer to come back, while one held at the bound keeps a usable slope (18 % of the peak at
    3) and switches back in a few steps. At a bound, the gradient that would push it further out is zeroed,
    so the decision does not drift beyond what the lever follows. The bound is in logit units: it depends
    neither on the scale of the loss nor on the step of the descent.
    """

    binary = True
    metric_features = ("logit",)  # the features of metric_values
    df: pd.DataFrame
    beta: float
    #: Bound on ``|z|``; ``inf`` leaves the logit free. A class default, so instances saved before it load.
    max_logit: float = 3.0
    #: Size of the step the gradient looks ahead to tell the levers about to switch
    #: (:func:`tensio.process.objective.gradient.decision_gradient`); 0 turns the look-ahead off. A class
    #: default, so instances saved before it get it too.
    lookahead: float = 1.0

    def baseline_logit(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def delta_factor(self) -> float:
        raise NotImplementedError

    def switch_scale(self, network: pn.Network) -> np.ndarray:
        """The physical variable a switch spans (0 when off), per lever."""
        raise NotImplementedError

    def logit_bound(self) -> np.ndarray:
        """The bound on ``|z|``, per lever: ``max_logit``, widened to the δ=0 logit, which a zero decision
        must reproduce."""
        return np.maximum(float(self.max_logit), np.abs(self.baseline_logit()))

    def _free_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """The logit *decision* asks for, before the bound."""
        return self.baseline_logit() + decision_delta(decision) * self.delta_factor

    def activation_logit(self, decision: HyperEdgeSet) -> np.ndarray:
        """Per-lever logit: on when > 0, so its distance from 0 is how close the lever is to switching."""
        bound = self.logit_bound()
        return np.clip(self._free_logit(decision), -bound, bound)

    def project_gradient(self, decision: HyperEdgeSet, gradient: np.ndarray) -> np.ndarray:
        """*gradient* with the entries zeroed that a descent step (``δ -= lr·gradient``) would use to push a
        logit further past the bound it already sits at."""
        bound, free = self.logit_bound(), self._free_logit(decision)
        move = -np.asarray(gradient, dtype=float) * self.delta_factor  # the direction a step moves the logit
        outward = ((free >= bound) & (move > 0.0)) | ((free <= -bound) & (move < 0.0))
        return np.where(outward, 0.0, gradient)

    def baseline_activation(self) -> np.ndarray:
        """On/off state at the δ=0 baseline."""
        return self.baseline_logit() > 0.0

    def metric_values(self, decision: HyperEdgeSet) -> dict:
        return {"feature": "logit", "binary": True, "value": self.activation_logit(decision),
                "baseline_active": self.baseline_activation()}

    def relaxation(self, network: pn.Network) -> dict:
        return dict(binary=True, z0=self.baseline_logit(), factor=self.delta_factor,
                    scale=self.switch_scale(network), max_logit=self.logit_bound(), beta=self.beta)

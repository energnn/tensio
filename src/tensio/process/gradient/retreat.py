# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Retreat gradient — the surrogate used when the load flow diverges and no real gradient exists.

Under the SGD update ``decision -= lr·grad``, returning ``grad = scale·decision`` moves the decision
toward the zero decision (all zeros: the network's own lever state, a feasible reference) instead of
dead-ending on a diverged operating point. This is what lets a descent — or a training step — continue past a member
whose physics blew up.

A LIBRARY capability, not a descent-loop-only one: a descent loop still catches divergence and calls this, but now the gradient
methods (``TensioProblem.get_gradient`` and, through it, the batch actors the trainer drives) can return a
retreat gradient IN PLACE OF RAISING, so a diverged member never crashes a batched/training step.
"""
import copy

import numpy as np
from energnn.graph import Graph


def retreat_gradient(decision: Graph, scale: float = 1.0) -> Graph:
    """Surrogate gradient ``scale·decision`` that retreats *decision* toward the zero decision.

    The effective retreat step is ``lr·scale·decision``: with ``lr·scale = 1`` it steps all the way to
    zero (more overshoots it), and *scale* tunes that independently of the learning rate.
    """
    grad = copy.deepcopy(decision)
    for hes in grad.hyper_edge_sets.values():
        hes.feature_array = scale * np.asarray(hes.feature_array, dtype=float)
    return grad

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The loss, the last of the objective's three blocks: what a solved network costs.

:class:`Loss` (:mod:`.loss`) evaluates the score over the monitored elements, from terms written once for the
score and for its gradient. Like the levers, it is described in two halves: :class:`LossSelection`
(:mod:`.selection`), which elements, fixed when a problem is created, and :class:`LossParameters`
(:mod:`.parameters`), the dead-bands and weights, which a run may still change. :mod:`.metrics` reports the
violations and monitoring metrics of a solved state; :mod:`.fictitious` finds the reduction injections that
keep a branch out of the score.
"""
from .loss import SCORE_TERMS, Loss, loss_cotangents, output_cotangents, tensio_loss
from .parameters import LossParameters
from .selection import LossSelection, MonitoredElements, select_monitored_elements

__all__ = ["SCORE_TERMS", "Loss", "LossParameters", "LossSelection", "MonitoredElements", "loss_cotangents",
           "output_cotangents", "select_monitored_elements", "tensio_loss"]

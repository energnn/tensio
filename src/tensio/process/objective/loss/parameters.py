# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The parameters of the loss: the half of its description a run may still change."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LossParameters:
    """The dead-bands and weights of the loss. A problem is created with them and keeps them, but a run may
    give its own to an instance built earlier. The other half of the loss's description,
    :class:`~tensio.process.objective.loss.selection.LossSelection`, is fixed when the problem is created.

    It reads straight from a config section, ``LossParameters(**cfg.loss.parameters)``, which refuses a key
    of the selection: a selection written in a run's config is an error, not a setting silently ignored.

    :param epsilon_i: Dead-band of the current term, as a fraction of the permanent limit.
    :param epsilon_v: Dead-band of the voltage term, as a fraction of the voltage range.
    :param lambda_i: Weight of the current overloads.
    :param lambda_v: Weight of the voltage dead-band.
    :param lambda_j: Weight of the Joule losses.
    """

    epsilon_i: float = 0.05
    epsilon_v: float = 0.05
    lambda_i: float = 1.0
    lambda_v: float = 1.0
    lambda_j: float = 1.0

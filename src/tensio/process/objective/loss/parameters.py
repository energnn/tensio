# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The parameters of the loss."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LossParameters:
    """The dead-bands and weights of the loss.

    :param epsilon_i: Dead-band of the current term, as a fraction of the permanent limit.
    :param epsilon_v: Dead-band of the voltage term, as a fraction of the voltage range.
    :param lambda_i: Weight of the current overloads.
    :param lambda_v: Weight of the voltage dead-band.
    :param lambda_j: Weight of the Joule losses, small by default: they are in MW, and are only there to
        separate equally compliant states.
    """

    epsilon_i: float = 0.05
    epsilon_v: float = 0.05
    lambda_i: float = 1.0
    lambda_v: float = 1.0
    lambda_j: float = 0.01

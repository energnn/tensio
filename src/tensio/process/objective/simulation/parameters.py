# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The parameters of the simulation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationParameters:
    """The parameters of the simulation, those of the load flow itself excepted
    (``default-loadflow-parameters.json``).

    :param retreat_scale: Coefficient of the gradient used when the load flow fails, ``retreat_scale·decision``.
        A step ``decision -= lr·gradient`` then goes back ``lr·retreat_scale`` of the way to the zero decision:
        1 goes all the way, more overshoots it.
    """

    retreat_scale: float = 0.01

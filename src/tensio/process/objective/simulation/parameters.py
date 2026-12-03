# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The parameters of the simulation: what a run may still change about it."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationParameters:
    """The parameters of the simulation. A problem is created with them and keeps them, but a run may give
    its own to an instance built earlier. The simulation has no selection: it solves the whole network. The
    parameters of the load flow itself are the package's own, ``default-loadflow-parameters.json``.

    It reads straight from a config section: ``SimulationParameters(**cfg.simulation.parameters)``.

    :param retreat_scale: Coefficient of the gradient the simulation sends back when it has no operating
        point to linearise about (the load flow at a decision diverges or raises): the retreat toward the
        zero decision, ``retreat_scale·decision``. Under the update ``decision -= lr·gradient`` it moves the
        decision back by ``lr·retreat_scale`` of its way to zero: with ``lr·retreat_scale = 1`` it steps all
        the way (more overshoots), and *retreat_scale* tunes that independently of the learning rate.
    """

    retreat_scale: float = 0.01

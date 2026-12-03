# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The process: the network and its objective (:mod:`tensio.process.objective`: levers, simulation, loss,
their score and its gradient).

The objective is a chain of three blocks, :class:`Levers`, :class:`Simulation` and :class:`Loss`, described
alike: a selection, fixed when a problem is created (:class:`LeverSelection`, :class:`LossSelection`; the
simulation has none, it solves the whole network), and parameters, which a run may still change
(:class:`LeverParameters`, :class:`SimulationParameters`, :class:`LossParameters`)."""
from .objective.levers import (
    FAMILIES,
    BinaryLeverParameters,
    ContinuousLeverParameters,
    ControllableGenerators,
    ControllableLines,
    ControllableSecondaryVoltageControlZones,
    ControllableShunts,
    LeverParameters,
    Levers,
    LeverSelection,
)
from .objective.loss import Loss, LossParameters, LossSelection
from .objective.simulation import Simulation, SimulationParameters
from .process import TensioProcess

__all__ = ["TensioProcess", "ControllableShunts", "ControllableLines", "ControllableSecondaryVoltageControlZones", "Loss",
           "ControllableGenerators", "FAMILIES", "Levers", "LeverSelection", "LeverParameters",
           "BinaryLeverParameters", "ContinuousLeverParameters", "LossSelection", "LossParameters",
           "Simulation", "SimulationParameters"]

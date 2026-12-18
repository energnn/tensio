# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The simulation, the second of the objective's three blocks: what the network becomes once the levers have
moved.

:class:`Simulation` (:mod:`.simulation`) runs the AC load flow a decision is evaluated with
(:mod:`.loadflow`) and its adjoint, which the gradient contracts the loss's cotangents through
(:mod:`.adjoint`), and remembers which decision the network is solved at. Like the levers and the loss it has
parameters a run may still change, :class:`SimulationParameters` (:mod:`.parameters`); it has no selection,
it solves the whole network. The load flow and its adjoint share the package's own load-flow parameters,
``default-loadflow-parameters.json``.
"""
from .loadflow import SENSITIVITY_PARAMETERS, TENSIO_DEFAULT_PARAMETERS, failing_outer_loops, run_simulation
from .parameters import SimulationParameters
from .simulation import Simulation, retreat_gradient

__all__ = ["SENSITIVITY_PARAMETERS", "TENSIO_DEFAULT_PARAMETERS", "Simulation", "SimulationParameters",
           "failing_outer_loops", "retreat_gradient", "run_simulation"]

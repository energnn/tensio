# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The four lever families a decision acts on — shunt compensators, lines, secondary voltage control
zones and generator voltage setpoints, one module each, plus what the on/off ones share (:mod:`.binary`) — and :class:`Levers`, which holds
them all: what a problem is created with. Binding them to a network prepares it (:mod:`.preparation`).

A decision holds one delta δ per lever, in the hyper-edge set named by the family's ``key``. Each family
maps δ to its physical action (``inject_decision``) and gives the gradient its relaxation
(:meth:`relaxation`, used by :mod:`tensio.process.objective.levers.relaxation`): the binary families switch on the sign of a
logit ``z = z0 + δ·factor``, relaxed by a straight-through sigmoid weighted by ``beta`` plus an
``alpha_reg`` prior pulling ``z`` toward 0; the secondary voltage control family moves a zone's target voltage linearly in δ, the generator one a
generator's voltage setpoint.

A family's ``key`` names it everywhere: its decision hyper-edge set, its ``problem.<key>`` run-config section
(whose keys are its constructor arguments), its ``TensioProcess`` attribute and its state in a saved instance.
Renaming any of these changes the saved format: bump :data:`tensio.problem_io.CODE_VERSION`.
"""
from .generators import ControllableGenerators
from .levers import Levers, LeverSelection
from .lines import ControllableLines
from .secondary_voltage_control import ControllableSecondaryVoltageControlZones
from .shunts import ControllableShunts

#: The lever families, in decision order.
FAMILIES = (ControllableShunts, ControllableLines, ControllableSecondaryVoltageControlZones, ControllableGenerators)

__all__ = ["FAMILIES", "ControllableGenerators", "ControllableLines", "ControllableSecondaryVoltageControlZones", "ControllableShunts",
           "LeverSelection", "Levers"]

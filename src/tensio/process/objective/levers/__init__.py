# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The levers, the first of the objective's three blocks: the four lever families a decision acts on — shunt compensators, lines, secondary voltage control
zones and generator voltage setpoints, one module each, plus what the on/off ones share (:mod:`.binary`) — and :class:`Levers`, which holds
them all. Building them on a network prepares it (:mod:`.preparation`);
:mod:`.metrics` summarises what a decision does to them.

A decision holds one delta δ per lever, in the hyper-edge set named by the family's ``key``. Each family
maps δ to its physical action (``inject_decision``) and gives the gradient its relaxation
(:meth:`relaxation`, used by :mod:`tensio.process.objective.levers.relaxation`): the binary families switch on the sign of a
logit ``z = z0 + δ·delta_factor``, held within ``±max_logit`` and relaxed by a straight-through sigmoid weighted by ``beta``; the secondary voltage control family moves a zone's target voltage linearly in δ, the generator one a
generator's voltage setpoint.

The levers are described in two halves, each with one field per family, named by the family's ``name``
(``shunts``, ``lines``, ``zones``, ``generators``): :class:`LeverSelection` (:mod:`.selection`), which
elements, fixed when a problem is created, and :class:`LeverParameters` (:mod:`.parameters`), how a decision
moves them, which a run may still change and each family holds as its ``parameters``.

A family's ``key`` names it in the data: its decision hyper-edge set, its ``TensioProcess`` attribute and its
state in a saved instance. Renaming it changes the saved format: bump :data:`tensio.problem_io.CODE_VERSION`.
"""
from .generators import ControllableGenerators
from .levers import FAMILIES, Levers
from .lines import ControllableLines
from .parameters import BinaryLeverParameters, ContinuousLeverParameters, LeverParameters
from .secondary_voltage_control import ControllableSecondaryVoltageControlZones
from .selection import FamilySelection, LeverSelection
from .shunts import ControllableShunts

#: The lever families, in decision order.
__all__ = [
           "FAMILIES",
           "BinaryLeverParameters",
           "ContinuousLeverParameters",
           "ControllableGenerators",
           "ControllableLines",
           "ControllableSecondaryVoltageControlZones",
           "ControllableShunts",
           "FamilySelection",
           "LeverParameters",
           "LeverSelection",
           "Levers",
]

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The objective of a decision, a chain of three blocks, each its own package:

* :mod:`.levers` — the levers turn a decision into physical actions on the network;
* :mod:`.simulation` — the AC load flow solves it;
* :mod:`.loss` — the loss reads what the solved network costs.

:mod:`.score` runs the chain forward, the score of a decision, and :mod:`.gradient` backward, its gradient:
the chain rule over the same three (the loss's cotangents, the simulation's adjoint, the levers' relaxation).

Each block is an object (``Levers``, ``Simulation``, ``Loss``) and the three are described alike: a
``selection``, fixed when a problem is created (``LeverSelection``, ``LossSelection``; the simulation has
none, it solves the whole network), and ``parameters``, which a run may still change (``LeverParameters``,
``SimulationParameters``, ``LossParameters``). All of them are re-exported by :mod:`tensio.process`."""

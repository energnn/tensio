# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The objective of a decision and everything it is made of: the levers that turn a decision into physical
actions (:mod:`.levers`), the AC load flow (:mod:`.simulation`), the loss over the monitored elements and its
terms, written once for the score and the gradient (:mod:`.loss`), their chain, the score of a decision
(:mod:`.score`), its gradient, the chain rule over the same three (:mod:`.gradient`), and the violation counts and monitoring metrics of a solved state (:mod:`.metrics`).
Two helpers of the loss sit beside them: which elements it monitors (:mod:`.selection`) and the reduction
injections that keep a branch out of the score (:mod:`.fictitious`). ``Loss`` and ``Levers`` are re-exported
by :mod:`tensio.process`."""

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""What the score is: the objective over the monitored elements (:mod:`.function`), its terms written once
for the score and the gradient (:mod:`.loss`), the violation counts and monitoring metrics of a solved state
(:mod:`.violations`), and the border-reduction injections that keep a branch out of the score
(:mod:`.fictitious`). ``ObjectiveFunction`` is re-exported by :mod:`tensio.process`."""

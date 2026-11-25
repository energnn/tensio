# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""How the score is differentiated: the loss's output cotangents contracted through the AC power flow by
one fused pypowsybl adjoint (:mod:`.adjoint`, entry point ``decision_gradient``), wrapped into decision space
by each family's relaxation (:mod:`.relaxation`), with the jits padded to stable shapes
(:mod:`.jit_padding`), and the retreat taken when the load flow diverges (:mod:`.retreat`)."""

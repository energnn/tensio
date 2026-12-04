# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The simulation: the AC load flow a decision is evaluated with (:mod:`.loadflow`), its adjoint, which the
gradient contracts the loss's cotangents through (:mod:`.adjoint`), and the parameters both share,
``default-loadflow-parameters.json``."""
from .loadflow import SENSITIVITY_PARAMETERS, TENSIO_DEFAULT_PARAMETERS, failing_outer_loops, run_simulation

__all__ = ["SENSITIVITY_PARAMETERS", "TENSIO_DEFAULT_PARAMETERS", "failing_outer_loops", "run_simulation"]

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Training on a dataset of problems: the Ray actors (:mod:`.actor`), the batch of them energnn trains
on (:mod:`.batch`, its collation and metrics) and the loader that downloads and batches the instances
(:mod:`.loader`). Nothing is re-exported here: import from the modules."""

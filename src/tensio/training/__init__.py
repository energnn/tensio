# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Training on problems: the batch of them energnn trains on (:class:`TensioProblemBatch`, with its collation
and its metrics), the loader that iterates over the batches of a list of networks
(:class:`TensioProblemLoader`), the Ray actors that host the members of a batch (:mod:`.actor`) and the
parameters of a run kept in its checkpoints (:mod:`.run_parameters`).

Both are made from pypowsybl networks only; :mod:`tensio.feature_store` has the ones made from the instances
and the datasets of a feature store."""
from .batch import BatchInitError, TensioProblemBatch
from .loader import TensioProblemLoader

__all__ = ["BatchInitError", "TensioProblemBatch", "TensioProblemLoader"]

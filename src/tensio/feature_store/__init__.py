# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The problem, the batch and the loader plugged into an energnn feature store, each on top of its base version:

* :class:`FeatureStoreProblem`, a :class:`~tensio.problem.TensioProblem` made from a network and a name, which
  registers in the store;
* :class:`FeatureStoreProblemBatch`, a :class:`~tensio.training.batch.TensioProblemBatch` made from instances
  of the store;
* :class:`FeatureStoreProblemLoader`, a :class:`~tensio.training.loader.TensioProblemLoader` made from a
  dataset of the store.

Building a dataset::

    problem = FeatureStoreProblem(network, name="42", config_id=cfg.id, filter_tags={"region": "north"})
    client.register_instance(problem)

Training on it::

    loader = FeatureStoreProblemLoader(dataset, client, batch_size=8, lever_parameters=..., loss_parameters=...)

Nothing else in tensio knows the feature store, whose client is an optional dependency: this package needs the
``feature-store`` extra, ``pip install tensio[feature-store]``.
"""
try:
    import energnn_feature_store_client  # noqa: F401
except ImportError as error:  # pragma: no cover - the extra is installed where the tests run
    raise ImportError("tensio.feature_store needs the feature store client, an optional dependency of tensio: "
                      "install it with the extra, e.g. pip install 'tensio[feature-store]'.") from error

from .batch import FeatureStoreProblemBatch
from .loader import FeatureStoreProblemLoader
from .problem import FeatureStoreProblem

__all__ = ["FeatureStoreProblem", "FeatureStoreProblemBatch", "FeatureStoreProblemLoader"]

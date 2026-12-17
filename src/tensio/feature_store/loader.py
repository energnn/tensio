# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The loader that iterates over a dataset of a feature store."""
from energnn.graph import GraphShape
from energnn_feature_store_client import FeatureStoreClient, ProblemDataset

from ..process import LeverParameters, LossParameters, SimulationParameters
from ..training.actor import TensioActorPool
from ..training.collation import normalize_shape
from ..training.loader import TensioProblemLoader
from .batch import FeatureStoreProblemBatch
from .sources import feature_store_sources


class FeatureStoreProblemLoader(TensioProblemLoader):
    """A :class:`~tensio.training.loader.TensioProblemLoader` over a dataset of a feature store: it yields one
    :class:`FeatureStoreProblemBatch` per iteration, whose actors each download their own instance::

        loader = FeatureStoreProblemLoader(dataset, client, batch_size=8)

    Every batch is padded to the largest context and the largest decision of the dataset, which the dataset
    declares (``context_max_shape``, ``decision_max_shape``): nothing is built to measure them.

    :param dataset: The dataset: the metadata of its instances and its two largest shapes.
    :param client: The client of the feature store it is in. It is sent to the actors.
    :param batch_size: Number of instances per batch.
    :param lever_parameters: The run's lever parameters, e.g. ``LeverParameters(shunts={"beta": 2.0})``: how
        a decision moves the levers (factors, ``beta``, ``max_logit``, ``lookahead``), which every instance
        uses in place of the ones it was built with. ``None`` keeps each instance's.
    :param simulation_parameters: The run's simulation parameters, e.g.
        ``SimulationParameters(retreat_scale=0.1)``, which every instance uses in place of the ones it was
        built with. ``None`` keeps each instance's.
    :param loss_parameters: The run's loss parameters, e.g. ``LossParameters(lambda_j=0.5)``: the dead-bands
        and weights (``epsilon_*``, ``lambda_*``), which every instance uses in place of the ones it was
        built with. ``None`` keeps each instance's.
    :param shuffle: Whether to shuffle the instances at each epoch.
    :param seed: Random seed used for shuffling.
    :param context_metrics: Whether batches return full context statistics when ``step_with_metrics=True``.
    :param actor_pool: The pool whose actors host the members of every batch, at least ``batch_size`` of them.
        ``None``: a new one.

    Each set of parameters replaces all of an instance's parameters for its block; an instance keeps the
    levers its decision acts on and the elements its loss optimises
    (:meth:`~tensio.process.TensioProcess.use_parameters`).
    """

    _batch_class = FeatureStoreProblemBatch

    def __init__(self, dataset: ProblemDataset, client: FeatureStoreClient, batch_size: int, *,
                 lever_parameters: LeverParameters | None = None,
                 simulation_parameters: SimulationParameters | None = None,
                 loss_parameters: LossParameters | None = None,
                 shuffle: bool = False, seed: int = 0, context_metrics: bool = False,
                 actor_pool: TensioActorPool | None = None):
        #: The dataset this loader iterates over, and the client of its feature store.
        self.dataset, self.client = dataset, client
        sources = feature_store_sources(dataset.instances, client, lever_parameters=lever_parameters,
                                        simulation_parameters=simulation_parameters,
                                        loss_parameters=loss_parameters)
        self._setup(sources, batch_size, shuffle=shuffle, seed=seed, context_metrics=context_metrics,
                    actor_pool=actor_pool,
                    context_max_shape=normalize_shape(GraphShape.from_jsonable_dict(dataset.context_max_shape)),
                    decision_max_shape=normalize_shape(GraphShape.from_jsonable_dict(dataset.decision_max_shape)))

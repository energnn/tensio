# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The batch whose members are instances of a feature store."""
from collections.abc import Sequence

from energnn_feature_store_client import FeatureStoreClient, ProblemMetadata

from ..process import LeverParameters, LossParameters, SimulationParameters
from ..training.actor import TensioActorPool
from ..training.batch import TensioProblemBatch
from .sources import feature_store_sources


class FeatureStoreProblemBatch(TensioProblemBatch):
    """A :class:`~tensio.training.batch.TensioProblemBatch` whose members are instances of a feature store::

        batch = FeatureStoreProblemBatch(dataset.instances[:8], client)

    Each actor downloads its OWN instance to its own node's disk, then loads it: no shared or driver
    filesystem is assumed, and the downloads run in parallel. A member that fails to download or to load is
    dropped and logged, as in the base batch.

    :param instances: The metadata of the instances (:class:`~energnn_feature_store_client.ProblemMetadata`),
        one member each.
    :param client: The client of the feature store they are in. It is sent to the actors.
    :param lever_parameters: How a decision moves the levers, which every member uses in place of the ones it
        was saved with, e.g. ``LeverParameters(shunts={"beta": 2.0})``; ``None`` keeps each member's.
    :param simulation_parameters: The parameters of the simulation, which every member uses in place of its
        own, e.g. ``SimulationParameters(retreat_scale=0.1)``; ``None`` keeps each member's.
    :param loss_parameters: The dead-bands and weights of the loss, which every member uses in place of its
        own, e.g. ``LossParameters(lambda_j=0.5)``; ``None`` keeps each member's.
    :param context_metrics: Whether ``get_context(step_with_metrics=True)`` returns full context stats.
    :param actor_pool: The pool whose actors host the members, at least one per instance. ``None``: a new one.
    :raises BatchInitError: If no member could be loaded.

    Each set of parameters replaces all of a member's parameters for its block. A member keeps its own
    selections, the levers its decision acts on and the elements its loss optimises, which were fixed when it
    was created (:meth:`~tensio.process.TensioProcess.use_parameters`).
    """

    def __init__(self, instances: Sequence[ProblemMetadata], client: FeatureStoreClient, *,
                 lever_parameters: LeverParameters | None = None,
                 simulation_parameters: SimulationParameters | None = None,
                 loss_parameters: LossParameters | None = None,
                 context_metrics: bool = False,
                 actor_pool: TensioActorPool | None = None):
        sources = feature_store_sources(instances, client, lever_parameters=lever_parameters,
                                        simulation_parameters=simulation_parameters,
                                        loss_parameters=loss_parameters)
        self._load(sources, context_metrics=context_metrics, actor_pool=actor_pool)

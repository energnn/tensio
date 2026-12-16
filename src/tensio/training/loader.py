# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

import logging
import random

import numpy as np
from energnn.graph import GraphShape
from energnn.problem import ProblemLoader
from energnn_feature_store_client import ProblemDataset

from ..graphs import TensioStructures
from ..process import LeverParameters, LossParameters, SimulationParameters
from .actor import TensioActorPool
from .batch import BatchInitError, TensioProblemBatch
from .sources import FeatureStoreSource

logger = logging.getLogger("tensio")
driver_logger = logging.getLogger(__name__)


class TensioProblemLoader(TensioStructures, ProblemLoader):
    """Iterator over :class:`~tensio.training.batch.TensioProblemBatch` instances for training or evaluation.

    Downloads problem instances from a remote
    :class:`~energnn_feature_store_client.FeatureStoreClient`, distributes them
    across the actors of a :class:`~tensio.training.actor.TensioActorPool`, and yields one
    :class:`~tensio.training.batch.TensioProblemBatch` per iteration.

    :param batch_size: Number of problem instances per batch, each hosted by an actor of the pool.
    :param dataset: Dataset object exposing instance paths and maximum graph shapes.
    :param actor_pool: The pool whose actors host the members of every batch, at least ``batch_size`` of them.
        Loaders given the same pool share its actors.
    :param shuffle: Whether to shuffle instances at each epoch.
    :param seed: Random seed used for shuffling.
    :param lever_parameters: The run's lever parameters, e.g. ``LeverParameters(shunts={"beta": 2.0})``: how
        a decision moves the levers (factors, ``beta``, ``max_logit``, ``lookahead``), which every instance
        uses in place of the ones it was built with. ``None`` keeps each instance's.
    :param simulation_parameters: The run's simulation parameters, e.g.
        ``SimulationParameters(retreat_scale=0.1)``, which every instance uses in place of the ones it was
        built with. ``None`` keeps each instance's.
    :param loss_parameters: The run's loss parameters, e.g. ``LossParameters(lambda_j=0.5)``: the dead-bands
        and weights (``epsilon_*``, ``lambda_*``), which every instance uses in place of the ones it was
        built with. ``None`` keeps each instance's. Each replaces all of an instance's parameters for its
        block; an
        instance keeps the levers its decision acts on and the elements its loss optimises
        (:meth:`~tensio.process.TensioProcess.use_parameters`).
    :param context_metrics: Whether batches return full context statistics when ``step_with_metrics=True``.
    :raises ValueError: If *actor_pool* has fewer than ``batch_size`` actors.
    """

    def __init__(
        self,
        batch_size: int,
        dataset: ProblemDataset,
        actor_pool: TensioActorPool,
        shuffle: bool = False,
        seed: int = 0,
        lever_parameters: LeverParameters | None = None,
        simulation_parameters: SimulationParameters | None = None,
        loss_parameters: LossParameters | None = None,
        feature_store_cfg=None,
        context_metrics: bool = False,
    ):
        if actor_pool.max_actors < batch_size:
            raise ValueError(f"A loader needs one actor per member of a batch: the pool has "
                             f"{actor_pool.max_actors} actor(s) for a batch size of {batch_size}.")
        self.batch_size = batch_size
        self.dataset = dataset
        # Config (not the instance) for the feature-store client, forwarded to the Ray actors so each
        # downloads its OWN instance on its OWN node (FeatureStoreSource) — the multi-node
        # path. None keeps the caller responsible for pre-placing files (single-node/testing).
        self.feature_store_cfg = feature_store_cfg
        self.actor_pool = actor_pool
        self.shuffle = shuffle
        self.context_metrics = context_metrics
        # Handed to every batch, whose actors use them as they load.
        self.lever_parameters = lever_parameters
        self.simulation_parameters = simulation_parameters
        self.loss_parameters = loss_parameters
        random.seed(seed)
        self.context_max_shape = GraphShape.from_jsonable_dict(self.dataset.context_max_shape)
        self.decision_max_shape = GraphShape.from_jsonable_dict(self.dataset.decision_max_shape)
        self.jit_pad_shapes = self._build_jit_pad_shapes()
        self.instances_count = self.dataset.size
        full_batch_count = self.instances_count // batch_size
        self.batch_count = full_batch_count if self.instances_count % batch_size == 0 else full_batch_count + 1
        self.current_step = 0

    def _build_jit_pad_shapes(self) -> dict:
        """Dataset-wide padding targets for the gradient's jits (``process.jit_pad_shapes``, see
        :func:`tensio.process.objective.jit_padding.target_len`), so they compile once for the whole run: the dataset's
        max context bus count and line + 2WT count (upper bounds of the monitored ones the loss reads), and
        the lever maxima of its decision shape."""
        def count(shape, key):
            return int(np.asarray(shape["hyper_edge_sets"].get(key, 0)).reshape(-1)[0])
        context, decision = self.context_max_shape, self.decision_max_shape
        return {"n_bus": count(context, "buses"),
                "n_branch": count(context, "lines") + count(context, "two_windings_transformers"),
                "levers": {k: count(decision, k) for k in decision["hyper_edge_sets"]}}

    def __iter__(self) -> "TensioProblemLoader":
        """Reset the iterator, optionally reshuffling the instance list.

        :returns: ``self``.
        """
        if self.shuffle:
            random.shuffle(self.dataset.instances)
        self.current_step = 0
        return self

    def __next__(self) -> TensioProblemBatch:
        """Return the next :class:`~tensio.training.batch.TensioProblemBatch`.

        Each actor downloads its OWN instance to node-local disk and loads it (multi-node safe — no shared
        driver filesystem assumed; downloads run in parallel across the actors). A slice whose actors all
        fail to download is reported with warnings and skipped; StopIteration is raised only once the
        dataset is exhausted.

        :returns: The next batch of problems.
        :raises StopIteration: When all instances have been consumed.
        """
        while True:
            if self.current_step >= self.instances_count:
                raise StopIteration

            batch_start = self.current_step
            batch_end = min(self.current_step + self.batch_size, self.instances_count)
            self.current_step = batch_end

            # Each actor downloads its own instance on its own node, from plain metadata dicts (no driver
            # download, no driver-local cache).
            sources = [
                FeatureStoreSource(meta={"name": m.name, "config_id": m.config_id,
                                         "code_version": m.code_version, "storage_path": m.storage_path},
                                   feature_store_cfg=self.feature_store_cfg)
                for m in self.dataset.instances[batch_start:batch_end]
            ]
            logger.debug(f"Loading problems {[s.label for s in sources]}")
            try:
                batch = TensioProblemBatch.create(
                    sources, self.actor_pool,
                    context_max_shape=self.context_max_shape,
                    zero_decision_max_shape=self.decision_max_shape,
                    jit_pad_shapes=self.jit_pad_shapes,
                    context_metrics=self.context_metrics,
                    lever_parameters=self.lever_parameters,
                    simulation_parameters=self.simulation_parameters,
                    loss_parameters=self.loss_parameters,
                )
            except BatchInitError as e:
                driver_logger.warning("Skipping instances [%d:%d]: %s", batch_start, batch_end, e)
                continue
            return batch

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return self.batch_count

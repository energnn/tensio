# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""The loader energnn trains on: it iterates over the batches of a list of networks."""
import logging
import random
from collections.abc import Sequence

import numpy as np
import pypowsybl.network as pn
from energnn.graph import GraphShape, max_shape
from energnn.problem import ProblemLoader

from ..graphs import TensioStructures
from ..process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters
from .actor import TensioActorPool
from .batch import BatchInitError, TensioProblemBatch
from .collation import normalize_shape
from .sources import network_sources

logger = logging.getLogger("tensio")
driver_logger = logging.getLogger(__name__)


class TensioProblemLoader(TensioStructures, ProblemLoader):
    """Iterates over the :class:`~tensio.training.batch.TensioProblemBatch` of a list of networks, for
    training or evaluation, compliant with the :class:`~energnn.problem.ProblemLoader` API. The networks and
    a batch size are all it takes::

        loader = TensioProblemLoader(networks, batch_size=4)

    Each batch gets the next networks, which the actors of a pool
    (:class:`~tensio.training.actor.TensioActorPool`) turn into problems on copies: the caller's networks are
    left untouched and serve every epoch. The batches share those actors, so a batch is to be used before the
    next one is asked for.

    Every problem is built once at construction, to measure the largest context and the largest decision
    of the dataset (:attr:`context_max_shape`, :attr:`decision_max_shape`). Every batch is padded to them, so
    that what runs on a batch (the model, the gradient's jits) is compiled once for the whole run.

    :param networks: The pypowsybl networks, one problem each.
    :param batch_size: Number of problems per batch.
    :param lever_selection: Which levers a decision acts on (:class:`~tensio.process.LeverSelection`): one
        for all the networks or a sequence of them, one per network. ``None`` = ``LeverSelection()``.
    :param lever_parameters: How a decision moves them, for all the problems
        (:class:`~tensio.process.LeverParameters`). ``None`` = ``LeverParameters()``.
    :param simulation_parameters: The parameters of the simulation, for all the problems
        (:class:`~tensio.process.SimulationParameters`). ``None`` = ``SimulationParameters()``.
    :param loss_selection: Which elements the loss optimises (:class:`~tensio.process.LossSelection`): one
        for all the networks or a sequence of them, one per network. ``None`` = ``LossSelection()``.
    :param loss_parameters: The dead-bands and weights of the loss, for all the problems
        (:class:`~tensio.process.LossParameters`). ``None`` = ``LossParameters()``.
    :param shuffle: Whether to shuffle the problems at each epoch.
    :param seed: Random seed used for shuffling.
    :param context_metrics: Whether batches return full context statistics when ``step_with_metrics=True``.
    :param actor_pool: The pool whose actors host the members of every batch, at least ``batch_size`` of them.
        Loaders given the same pool share its actors. ``None``: a new pool of ``batch_size`` actors.
    :raises ValueError: If there is no network, or if *actor_pool* has fewer than ``batch_size`` actors.
    :raises BatchInitError: If no problem could be built.

    A loader belongs to no feature store: :class:`tensio.feature_store.FeatureStoreProblemLoader` is the one
    that iterates over a dataset of one.
    """

    #: The batches this loader yields.
    _batch_class = TensioProblemBatch

    def __init__(self, networks: Sequence[pn.Network], batch_size: int, *,
                 lever_selection: LeverSelection | Sequence[LeverSelection] | None = None,
                 lever_parameters: LeverParameters | None = None,
                 simulation_parameters: SimulationParameters | None = None,
                 loss_selection: LossSelection | Sequence[LossSelection] | None = None,
                 loss_parameters: LossParameters | None = None,
                 shuffle: bool = False, seed: int = 0, context_metrics: bool = False,
                 actor_pool: TensioActorPool | None = None):
        sources = network_sources(networks, lever_selection=lever_selection, lever_parameters=lever_parameters,
                                  simulation_parameters=simulation_parameters, loss_selection=loss_selection,
                                  loss_parameters=loss_parameters)
        self._setup(sources, batch_size, shuffle=shuffle, seed=seed, context_metrics=context_metrics,
                    actor_pool=actor_pool)

    def _setup(self, sources: list, batch_size: int, *, shuffle: bool, seed: int, context_metrics: bool,
               actor_pool: TensioActorPool | None, context_max_shape: GraphShape | None = None,
               decision_max_shape: GraphShape | None = None) -> None:
        """Make this the loader of *sources* (:mod:`tensio.training.sources`), one problem each. The two shapes
        are those every batch is padded to; ``None``: measured, by building every problem once."""
        if actor_pool is not None and actor_pool.max_actors < batch_size:
            raise ValueError(f"A loader needs one actor per member of a batch: the pool has "
                             f"{actor_pool.max_actors} actor(s) for a batch size of {batch_size}.")
        #: What each problem is loaded from, in the order of the current epoch.
        self.sources = list(sources)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.context_metrics = context_metrics
        #: The pool whose actors host the members of every batch.
        self.actor_pool = TensioActorPool(max_actors=batch_size) if actor_pool is None else actor_pool
        self._random = random.Random(seed)
        self.instances_count = len(self.sources)
        self.batch_count = -(-self.instances_count // batch_size)
        self.current_step = 0
        #: The shapes every batch is padded to, the largest of the dataset, and the padding targets of the
        #: gradient's jits made from them.
        self.context_max_shape, self.decision_max_shape, self.jit_pad_shapes = context_max_shape, decision_max_shape, None
        if context_max_shape is None or decision_max_shape is None:
            self.context_max_shape, self.decision_max_shape = self._measured_max_shapes()
        self.jit_pad_shapes = self._build_jit_pad_shapes()

    def _batch(self, sources: list) -> TensioProblemBatch:
        """The batch of *sources*, padded to the shapes of the dataset (to its own largest member while they
        are being measured)."""
        return self._batch_class._from_sources(
            sources, actor_pool=self.actor_pool, context_metrics=self.context_metrics,
            context_max_shape=self.context_max_shape, zero_decision_max_shape=self.decision_max_shape,
            jit_pad_shapes=self.jit_pad_shapes)

    def _measured_max_shapes(self) -> tuple[GraphShape, GraphShape]:
        """The largest context and the largest decision of the dataset, each batch built once to read them."""
        if not self.sources:
            raise ValueError("A loader needs at least one network.")
        context_shapes, decision_shapes = [], []
        for start in range(0, self.instances_count, self.batch_size):
            try:
                batch = self._batch(self.sources[start:start + self.batch_size])
            except BatchInitError as e:
                driver_logger.warning("Problems [%d:%d] could not be measured: %s", start, start + self.batch_size, e)
                continue
            context_shapes.append(batch.max_context_shape)
            decision_shapes.append(batch.max_zero_decision_shape)
        if not context_shapes:
            raise BatchInitError("no problem of the loader could be built")
        return normalize_shape(max_shape(context_shapes)), normalize_shape(max_shape(decision_shapes))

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
        """Reset the iterator, optionally reshuffling the problems.

        :returns: ``self``.
        """
        if self.shuffle:
            self._random.shuffle(self.sources)
        self.current_step = 0
        return self

    def __next__(self) -> TensioProblemBatch:
        """Return the next batch, each of its members loaded by its own actor. A slice whose members all fail
        to load is reported with a warning and skipped; StopIteration is raised only once the dataset is
        exhausted.

        :returns: The next batch of problems.
        :raises StopIteration: When all the problems have been consumed.
        """
        while True:
            if self.current_step >= self.instances_count:
                raise StopIteration

            batch_start = self.current_step
            batch_end = min(self.current_step + self.batch_size, self.instances_count)
            self.current_step = batch_end

            sources = self.sources[batch_start:batch_end]
            logger.debug(f"Loading problems {[source.label for source in sources]}")
            try:
                return self._batch(sources)
            except BatchInitError as e:
                driver_logger.warning("Skipping problems [%d:%d]: %s", batch_start, batch_end, e)

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return self.batch_count

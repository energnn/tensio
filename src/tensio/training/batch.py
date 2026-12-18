# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""The batch of problems energnn trains on: one problem per network, each in its own Ray actor."""
import logging
import time
from collections.abc import Sequence

import pypowsybl.network as pn
import ray
from energnn.graph import Graph, GraphShape, collate_graphs, max_shape
from energnn.problem import ProblemBatch

from ..graphs import TensioGraphs
from ..process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters
from .actor import TensioActorPool
from .collation import normalize_shape, pad_for_collation, split
from .lever_metrics import aggregate_switching_counts
from .metrics import gradient_norm_metrics, merge_member_metrics
from .sources import network_sources, summarize_failures

logger = logging.getLogger("tensio")
driver_logger = logging.getLogger(__name__)


class BatchInitError(RuntimeError):
    """No member of a batch could load its source."""


class TensioProblemBatch(TensioGraphs, ProblemBatch):
    """A batch of :class:`~tensio.problem.TensioProblem`, one per network, compliant with the
    :class:`~energnn.problem.ProblemBatch` API. A list of pypowsybl networks is all it takes::

        batch = TensioProblemBatch(networks)

    Each member runs in its own Ray actor (:class:`~tensio.training.actor.TensioProblemRay`), which builds
    ``TensioProblem(network, ...)`` on a copy of its network: the caller's networks are left untouched. The
    contexts and the decisions are padded to the largest member's and collated into one graph.

    A member whose problem cannot be built is dropped and logged: :attr:`names` and :attr:`failures` say
    which.

    :param networks: The pypowsybl networks, one member each.
    :param lever_selection: Which levers a decision acts on (:class:`~tensio.process.LeverSelection`): one
        for all the networks or a sequence of them, one per network. ``None`` = ``LeverSelection()``.
    :param lever_parameters: How a decision moves them, for all the members
        (:class:`~tensio.process.LeverParameters`). ``None`` = ``LeverParameters()``.
    :param simulation_parameters: The parameters of the simulation, for all the members
        (:class:`~tensio.process.SimulationParameters`). ``None`` = ``SimulationParameters()``.
    :param loss_selection: Which elements the loss optimises (:class:`~tensio.process.LossSelection`): one
        for all the networks or a sequence of them, one per network. ``None`` = ``LossSelection()``.
    :param loss_parameters: The dead-bands and weights of the loss, for all the members
        (:class:`~tensio.process.LossParameters`). ``None`` = ``LossParameters()``.
    :param context_metrics: Whether ``get_context(step_with_metrics=True)`` returns full context stats.
    :param actor_pool: The pool whose actors host the members, at least one per network
        (:class:`~tensio.training.actor.TensioActorPool`, which sets their size). ``None``: a new pool of one
        actor per network.
    :raises BatchInitError: If no member could be built.
    :raises ValueError: If *actor_pool* has fewer actors than there are networks.

    A batch belongs to no feature store: :class:`tensio.feature_store.FeatureStoreProblemBatch` is the one
    whose members are instances of one.
    """

    def __init__(self, networks: Sequence[pn.Network], *,
                 lever_selection: LeverSelection | Sequence[LeverSelection] | None = None,
                 lever_parameters: LeverParameters | None = None,
                 simulation_parameters: SimulationParameters | None = None,
                 loss_selection: LossSelection | Sequence[LossSelection] | None = None,
                 loss_parameters: LossParameters | None = None,
                 context_metrics: bool = False,
                 actor_pool: TensioActorPool | None = None):
        sources = network_sources(networks, lever_selection=lever_selection, lever_parameters=lever_parameters,
                                  simulation_parameters=simulation_parameters, loss_selection=loss_selection,
                                  loss_parameters=loss_parameters)
        self._load(sources, context_metrics=context_metrics, actor_pool=actor_pool)

    @classmethod
    def _from_sources(cls, sources: list, **options) -> "TensioProblemBatch":
        """The batch of *sources* (:mod:`tensio.training.sources`), with the options of :meth:`_load`: how a
        loader builds its batches, padded to the shapes of its whole dataset."""
        batch = cls.__new__(cls)
        batch._load(sources, **options)
        return batch

    def _load(self, sources: list, *, context_metrics: bool = False, actor_pool: TensioActorPool | None = None,
              context_max_shape: GraphShape | None = None, zero_decision_max_shape: GraphShape | None = None,
              jit_pad_shapes: dict | None = None) -> None:
        """Make this the batch of *sources*, each loaded by its own actor, the first ``len(sources)`` of
        *actor_pool*.

        :param context_max_shape: Context padding shape; ``None``: the largest member's.
        :param zero_decision_max_shape: Decision padding shape; ``None``: the largest member's.
        :param jit_pad_shapes: Dataset-wide padding targets of the gradient's jits, set on every member.
        """
        if actor_pool is None:
            actor_pool = TensioActorPool(max_actors=max(len(sources), 1))
        elif actor_pool.max_actors < len(sources):
            raise ValueError(f"A batch needs one actor per member: the pool has {actor_pool.max_actors} actor(s) "
                             f"for {len(sources)} source(s).")
        actors = actor_pool.actors[: len(sources)]
        results = ray.get([actor.initialize.remote(source=source, jit_pad_shapes=jit_pad_shapes)
                           for actor, source in zip(actors, sources)])
        failures = [result for result in results if not result.success]
        good = [(actor, result.name) for actor, result in zip(actors, results) if result.success]
        if failures:
            driver_logger.warning("%d/%d batch member(s) failed to load and were dropped: %s",
                                  len(failures), len(results), summarize_failures(failures))
        if not good:
            raise BatchInitError(f"no batch member loaded: {summarize_failures(failures)}")

        #: The actors that host the members, in batch order.
        self.actors = [actor for actor, _ in good]
        #: The members, in batch order.
        self.names = [name for _, name in good]
        #: The ``InitResult`` of each source that failed to load, its member dropped.
        self.failures = failures
        self.context_metrics = context_metrics

        def collated(graphs: list[Graph], shape: GraphShape | None) -> tuple[Graph, GraphShape]:
            shape = shape if shape is not None else normalize_shape(max_shape([g.true_shape for g in graphs]))
            pad_for_collation(graphs, shape)
            return collate_graphs(graphs), shape

        #: The collated context of the members, and the shape each was padded to.
        self.context, self.max_context_shape = collated(
            [g for g, _ in ray.get([actor.get_context.remote() for actor in self.actors])], context_max_shape)
        #: The collated zero decision of the members, and the shape each was padded to.
        self.zero_decision, self.max_zero_decision_shape = collated(
            [g for g, _ in ray.get([actor.get_zero_decision.remote() for actor in self.actors])],
            zero_decision_max_shape)

    def _score_decision_list(
        self, *, decision_list: list[Graph], step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[list[float], dict]:
        score_metrics_list = ray.get([
            actor.get_score.remote(decision=d, step_with_metrics=step_with_metrics, step=step)
            for actor, d in zip(self.actors, decision_list)
        ])
        scores, metrics_list = zip(*score_metrics_list)
        return list(scores), aggregate_switching_counts(merge_member_metrics(list(metrics_list)))

    _statistics_axis = 1

    def _graph_out(self, graph: Graph) -> Graph:
        # Hand the trainer a Jax-backed graph: the model runs under nnx.jit and its metrics statistics read the
        # graph's own backend — a numpy backend there hits jax tracers and raises. get_gradient is converted the
        # same way so the training vjp's primal (decision) and cotangent (gradient) share a backend (the Graph
        # backend is pytree aux-data and must match). Statistics stay on the numpy copy.
        return Graph.to_jax_backend(graph=graph)

    def get_gradient(
        self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[Graph, dict]:
        """Estimate gradients for all problems in the batch in parallel.

        The batch decision is split into individual graphs, unpadded, dispatched
        to each Ray actor, then re-padded and collated into a single gradient graph.

        :param decision: Collated decision graph for the whole batch.
        :param step_with_metrics: Whether this step collects metrics. Return metrics only when True (and, by
            convention, only if the problem was built to produce them).
            The returned dict has the form ``{key: [val_actor_0, val_actor_1, …]}``
            where keys are flattened with ``"/"`` (e.g. ``"compute_gradient/…"``). When true, the same
            ``compute_score/...`` objective metrics as :meth:`get_score` are collected before the gradient.
        :param step: Training step forwarded to each actor.
        :returns: ``(gradient, metrics)``.
        """
        start_time = time.perf_counter()

        decision_list = split(decision)
        metrics = {}
        if step_with_metrics:
            _, score_metrics = self._score_decision_list(
                decision_list=decision_list,
                step_with_metrics=True,
                step=step,
            )
            metrics.update(score_metrics)

        gradient_metrics_list = ray.get([
            actor.get_gradient.remote(decision=d, step_with_metrics=step_with_metrics, step=step)
            for actor, d in zip(self.actors, decision_list)
        ])
        gradient_list, gradient_metrics_list = zip(*gradient_metrics_list)
        pad_for_collation(list(gradient_list), self.max_zero_decision_shape)
        gradient = collate_graphs(list(gradient_list))

        logger.debug(f"Batch gradient estimated in {time.perf_counter() - start_time:.2f}s")

        metrics.update(merge_member_metrics(list(gradient_metrics_list)))
        if step_with_metrics:
            metrics.update(gradient_norm_metrics(gradient))
        return self._graph_out(gradient), metrics

    def get_score(
        self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[list[float], dict]:
        """Evaluate the cost for each problem in the batch in parallel.

        :param decision: Collated decision graph for the whole batch.
        :param step_with_metrics: Whether this step collects metrics. Return metrics only when True (and, by
            convention, only if the problem was built to produce them).
            The returned dict has the form ``{key: [val_actor_0, val_actor_1, …]}``
            where keys are flattened with ``"/"`` (e.g. ``"compute_score/score"``,
            ``"compute_score/delta_score"``,
            ``"compute_score/other/n_line_violations"``, …).
            See :meth:`~tensio.problem.TensioProblem.get_score` for the full list of keys.
        :param step: Training step forwarded to each actor.
        :returns: ``(scores, metrics)`` where *scores* is a list of floats, one per problem.
        """
        scores, metrics = self._score_decision_list(
            decision_list=split(decision),
            step_with_metrics=step_with_metrics,
            step=step,
        )
        return scores, metrics

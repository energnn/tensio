# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

import logging
import time

import ray
from energnn.graph import Graph, GraphShape, collate_graphs, max_shape
from energnn.problem import ProblemBatch

from ..graphs import TensioGraphs
from ..process import LeverParameters, LossParameters, SimulationParameters
from .actor import TensioActorPool
from .collation import normalize_shape, pad_for_collation, split
from .lever_metrics import aggregate_switching_counts
from .metrics import gradient_norm_metrics, merge_member_metrics
from .sources import FeatureStoreSource, FileSource, SavedSource, summarize_failures

logger = logging.getLogger("tensio")
driver_logger = logging.getLogger(__name__)


class BatchInitError(RuntimeError):
    """No member of a batch could load its source."""


class TensioProblemBatch(TensioGraphs, ProblemBatch):
    """Batch of :class:`~tensio.problem.TensioProblem` instances running as Ray actors.

    Orchestrates parallel computation across the actors of a
    :class:`~tensio.training.actor.TensioActorPool`. Context and decision graphs are padded to a common maximum
    shape, then collated into a single batched graph for GNN processing.

    :param actors: The actors that host a member, in batch order.
    :param context: Collated context graph for the whole batch.
    :param max_context_shape: Padding shape used for context graphs.
    :param zero_decision: Collated zero-decision graph for the whole batch.
    :param max_zero_decision_shape: Padding shape used for decision graphs.
    :param context_metrics: Whether ``get_context(step_with_metrics=True)`` returns full context stats.

    Built by :meth:`create`, which also sets ``names`` (the members, in batch order) and ``failures`` (the
    ``InitResult`` of each source that failed to load, its member dropped).
    """

    def __init__(
        self,
        actors: list,
        context: Graph,
        max_context_shape: GraphShape,
        zero_decision: Graph,
        max_zero_decision_shape: GraphShape,
        context_metrics: bool = False,
    ):
        self.actors = list(actors)
        self.context = context
        self.max_context_shape = max_context_shape
        self.zero_decision = zero_decision
        self.max_zero_decision_shape = max_zero_decision_shape
        self.context_metrics = context_metrics
        self.names: list[str] = []
        self.failures: list = []

    def _score_decision_list(
        self, *, decision_list: list[Graph], step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[list[float], dict]:
        score_metrics_list = ray.get([
            actor.get_score.remote(decision=d, step_with_metrics=step_with_metrics, step=step)
            for actor, d in zip(self.actors, decision_list)
        ])
        scores, metrics_list = zip(*score_metrics_list)
        return list(scores), aggregate_switching_counts(merge_member_metrics(list(metrics_list)))

    @classmethod
    def _collate(cls, actors: list, max_context_shape: GraphShape | None,
                 max_zero_decision_shape: GraphShape | None, context_metrics: bool) -> "TensioProblemBatch":
        """The batch of the initialised *actors*: their contexts and zero decisions padded to the given shapes
        (``None``: the largest member's) and collated."""
        def collated(graphs: list[Graph], shape: GraphShape | None) -> tuple[Graph, GraphShape]:
            shape = shape if shape is not None else normalize_shape(max_shape([g.true_shape for g in graphs]))
            pad_for_collation(graphs, shape)
            return collate_graphs(graphs), shape

        context, context_shape = collated([g for g, _ in ray.get([a.get_context.remote() for a in actors])],
                                          max_context_shape)
        zero_decision, zero_shape = collated([g for g, _ in ray.get([a.get_zero_decision.remote() for a in actors])],
                                             max_zero_decision_shape)
        return cls(actors, context, context_shape, zero_decision, zero_shape,
                   context_metrics=context_metrics)

    @classmethod
    def create(
        cls,
        sources: list["FileSource | SavedSource | FeatureStoreSource"],
        actor_pool: TensioActorPool,
        *,
        context_max_shape: GraphShape | None = None,
        zero_decision_max_shape: GraphShape | None = None,
        jit_pad_shapes: dict | None = None,
        context_metrics: bool = False,
        lever_parameters: LeverParameters | None = None,
        simulation_parameters: SimulationParameters | None = None,
        loss_parameters: LossParameters | None = None,
    ) -> "TensioProblemBatch":
        """The batch of *sources*, each loaded by its own actor, the first ``len(sources)`` of *actor_pool*
        (see :class:`~tensio.training.sources.FeatureStoreSource` for the multi-node path).

        A member whose source fails to load is dropped and logged; ``names`` / ``failures`` say which. Raises
        :class:`BatchInitError` when none loads.

        :param actor_pool: The pool the batch takes its actors from.
        :param context_max_shape: Context padding shape; ``None``: the largest member's.
        :param zero_decision_max_shape: Decision padding shape; ``None``: the largest member's.
        :param jit_pad_shapes: Dataset-wide padding targets of the gradient's jits, set on every member.
        :param context_metrics: Whether ``get_context(step_with_metrics=True)`` returns full context stats.
        :param lever_parameters: How a decision moves the levers, which every member uses in place of its
            own, e.g. ``LeverParameters(shunts={"beta": 2.0})``; ``None`` keeps each member's.
        :param simulation_parameters: The parameters of the simulation, which every member uses in place of
            its own, e.g. ``SimulationParameters(retreat_scale=0.1)``; ``None`` keeps each member's.
        :param loss_parameters: The dead-bands and weights of the loss, which every member uses in place of
            its own, e.g. ``LossParameters(lambda_j=0.5)``; ``None`` keeps each member's. Each replaces all
            of a member's parameters for its block; a member keeps its own selections
            (:meth:`~tensio.process.TensioProcess.use_parameters`).
        :raises ValueError: If *actor_pool* has fewer actors than there are sources.
        """
        if actor_pool.max_actors < len(sources):
            raise ValueError(f"A batch needs one actor per member: the pool has {actor_pool.max_actors} actor(s) "
                             f"for {len(sources)} source(s).")
        actors = actor_pool.actors[: len(sources)]
        results = ray.get([actor.initialize.remote(source=source, jit_pad_shapes=jit_pad_shapes,
                                                   lever_parameters=lever_parameters,
                                                   simulation_parameters=simulation_parameters,
                                                   loss_parameters=loss_parameters)
                           for actor, source in zip(actors, sources)])
        failures = [result for result in results if not result.success]
        good = [(actor, result.name) for actor, result in zip(actors, results) if result.success]
        if failures:
            driver_logger.warning("%d/%d batch member(s) failed to load and were dropped: %s",
                                  len(failures), len(results), summarize_failures(failures))
        if not good:
            raise BatchInitError(f"no batch member loaded: {summarize_failures(failures)}")
        batch = cls._collate([actor for actor, _ in good], context_max_shape, zero_decision_max_shape,
                             context_metrics)
        batch.names = [name for _, name in good]
        batch.failures = failures
        return batch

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

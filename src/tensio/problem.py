# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

import pypowsybl.network as pn
from energnn.graph import Graph
from energnn.problem import Problem
from energnn_feature_store_client import ProblemMetadata

from .graphs import TensioGraphs, build_zero_decision
from .problem_io import CODE_VERSION, read_instance, read_metadata, write_instance
from .process import (
    LeverParameters,
    LeverSelection,
    LossParameters,
    LossSelection,
    SimulationParameters,
    TensioProcess,
)


class TensioProblem(TensioGraphs, Problem):
    """Tertiary Voltage Control problem compliant with the :class:`~energnn.problem.Problem` API.

    Wraps a :class:`~tensio.process.TensioProcess` instance and exposes the context
    graph, the zero-decision graph, and the score / gradient oracles expected
    by energnn trainers.

    :param process: Underlying simulation engine.
    :param context: Pre-computed context graph (output of :meth:`TensioProcess.extract_context`).
    :param zero_decision: Pre-computed zero decision graph (output of :func:`build_zero_decision`).
    :param metadata: Feature-store metadata of the instance (:meth:`create` builds it from a ``name``).
    """

    def __init__(
            self,
            *,
            process: TensioProcess,
            context: Graph | None,
            zero_decision: Graph | None,
            metadata: ProblemMetadata | None = None,
    ):
        self.process = process
        self.context = context
        self.zero_decision = zero_decision
        self.metadata = metadata

    @staticmethod
    def get_code_version() -> int:
        """Return the serialisation version of this class."""
        return CODE_VERSION

    def get_metadata(self):
        """Return the feature-store :class:`ProblemMetadata` of this instance, which
        :meth:`~energnn_feature_store_client.FeatureStoreClient.register_instance` reads.

        :raises ValueError: If the problem has none: it was created without a ``name`` (:meth:`create`).
        """
        if self.metadata is None:
            raise ValueError("This problem has no metadata: create it with a name, "
                             "TensioProblem.create(network, name=...).")
        return self.metadata

    @classmethod
    def create(cls, network: pn.Network, *, lever_selection: LeverSelection | None = None,
               lever_parameters: LeverParameters | None = None,
               simulation_parameters: SimulationParameters | None = None,
               loss_selection: LossSelection | None = None,
               loss_parameters: LossParameters | None = None, name: str | None = None, config_id: str = "",
               filter_tags: dict | None = None) -> "TensioProblem":
        """Build a :class:`TensioProblem` from a pypowsybl network; everything else is optional.

        ``TensioProblem.create(network)`` opens every linear shunt compensator, every
        secondary voltage control zone the network carries and the voltage setpoint of every regulating
        generator no zone drives to the tertiary control, and optimises every
        line, two-winding transformer and bus with the default cost function. The network is prepared
        **in place** and kept by the problem: pass a copy if the caller's network must stay untouched.

        To work on a part of a large network only, reduce it first
        (:func:`tensio.reduction.reduce_around`).

        :param network: The pypowsybl network.
        :param lever_selection: Which shunts, zones and generators a decision acts on
            (:class:`~tensio.process.LeverSelection`), e.g. ``LeverSelection(shunts=[...], zones=False)``.
            ``None`` = ``LeverSelection()``.
        :param lever_parameters: How a decision moves them (:class:`~tensio.process.LeverParameters`), e.g.
            ``LeverParameters(shunts={"delta_factor": 0.5})``. ``None`` = ``LeverParameters()``.
        :param simulation_parameters: The parameters of the simulation
            (:class:`~tensio.process.SimulationParameters`), e.g. ``SimulationParameters(retreat_scale=0.1)``.
            ``None`` = ``SimulationParameters()``.
        :param loss_selection: Which lines, transformers and buses the loss optimizes
            (:class:`~tensio.process.LossSelection`), e.g. ``LossSelection(min_nominal_v=200.0)``.
            ``None`` = ``LossSelection()``.
        :param loss_parameters: The dead-bands and weights of the loss
            (:class:`~tensio.process.LossParameters`), e.g. ``LossParameters(lambda_j=0.01)``.
            ``None`` = ``LossParameters()``.
        :param name: Unique name of the instance in a dataset, which gives it its feature-store metadata
            (:meth:`get_metadata`: this name, *config_id*, *filter_tags*, the code version and the shapes of
            its context and decision). ``None``: a problem that is not meant to be registered, without metadata.
        :param config_id: Identifier of the build configuration that generated this instance.
        :param filter_tags: Tags used to select this instance into datasets (e.g. date, region).
        :returns: A fully initialized :class:`TensioProblem`.
        :raises ValueError: If *config_id* or *filter_tags* is given without a *name*.

        They describe the three blocks a decision goes through, levers, simulation and loss, and are left
        untouched, so the same ones can create several problems. The two selections fix the shape of the
        context and of the decision and stay with the problem; the three sets of parameters are the ones a
        run may replace later (:meth:`load`). Each reads from a config section,
        e.g. ``LossSelection(**cfg.loss.selection)``. Reading the network from a file is the caller's
        (``pypowsybl.network.load``); lever lists in CSV files are read by
        :meth:`LeverSelection.from_csv <tensio.process.LeverSelection.from_csv>`.
        """
        if name is None and (config_id or filter_tags):
            raise ValueError("config_id and filter_tags describe a named instance: give a name too.")
        process = TensioProcess.build(network=network, lever_selection=lever_selection,
                                      lever_parameters=lever_parameters,
                                      simulation_parameters=simulation_parameters,
                                      loss_selection=loss_selection, loss_parameters=loss_parameters)
        context = process.extract_context()
        problem = cls(process=process, context=context, zero_decision=build_zero_decision(context))
        if name is not None:
            problem.metadata = ProblemMetadata(
                name=name,
                config_id=config_id,
                code_version=cls.get_code_version(),
                context_shape=problem.context.true_shape.to_jsonable_dict(),
                decision_shape=problem.zero_decision.true_shape.to_jsonable_dict(),
                filter_tags=filter_tags or {},
            )
        return problem

    @classmethod
    def load(cls, *, path: str, lever_parameters: LeverParameters | None = None,
             simulation_parameters: SimulationParameters | None = None,
             loss_parameters: LossParameters | None = None) -> "TensioProblem":
        """Load an instance written by :meth:`save` (:func:`~tensio.problem_io.read_instance`).

        :param path: The archive or directory.
        :param lever_parameters: How a decision moves the levers (factors, ``beta``, ``max_logit``,
            ``lookahead``), in place of the saved ones, e.g. ``LeverParameters(shunts={"beta": 2.0})``.
            ``None`` keeps the saved parameters.
        :param simulation_parameters: The parameters of the simulation (``retreat_scale``), in place of the
            saved ones, e.g. ``SimulationParameters(retreat_scale=0.1)``. ``None`` keeps the saved ones.
        :param loss_parameters: The dead-bands and weights of the loss (``epsilon_*``, ``lambda_*``), in
            place of the saved ones, e.g. ``LossParameters(lambda_j=0.5)``. ``None`` keeps the saved ones.

        Given parameters replace ALL the saved ones of their block (one left to its default replaces the
        saved value with that default). The instance keeps the levers its decision acts on and the elements its loss
        optimises (:meth:`TensioProcess.use_parameters <tensio.process.TensioProcess.use_parameters>`).

        :raises ValueError: If the on-disk code version is not one that is read.
        """
        process, context, metadata = read_instance(path)
        process.use_parameters(lever_parameters=lever_parameters, simulation_parameters=simulation_parameters,
                               loss_parameters=loss_parameters)
        return cls(process=process, context=context, zero_decision=build_zero_decision(context), metadata=metadata)

    @staticmethod
    def read_metadata(*, path: str) -> dict:
        """The ``metadata.json`` of a saved instance, without loading it
        (:func:`~tensio.problem_io.read_metadata`)."""
        return read_metadata(path)

    def save(self, *, path: str, iidm_format: str = "BIIDM") -> None:
        """Write this instance at *path* (:func:`~tensio.problem_io.write_instance`): a ``.zip`` archive when
        *path* ends in ``.zip``, else a directory."""
        write_instance(path, process=self.process, context=self.context, metadata=self.metadata,
                       iidm_format=iidm_format)

    def get_score(self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None) -> tuple[float, dict]:
        """Evaluate the cost of *decision* by running an AC power flow.

        :param decision: Decision graph to inject and evaluate.
        :param step_with_metrics: Whether this step collects metrics. Return metrics only when True (and, by
            convention, only if the problem was built to produce them).
        :param step: Training step (unused, kept for API compliance).
        :returns: ``(score, info)`` where ``info["compute_score"]`` contains
            (when ``step_with_metrics=True``):

            * ``score``, ``line_overflow_score``, ``twt_overflow_score``,
              ``bus_voltage_score``, ``line_joule_score``, ``twt_joule_score``
            * ``delta_<key>`` for each term above (post-decision minus pre-decision)
            * ``other``: physical monitoring metrics — ``n_line_violations``,
              ``max_line_overflow_pu``, ``n_twt_violations``, ``max_twt_overflow_pu``,
              ``n_bus_v_high``, ``n_bus_v_low``, ``max_v_overrange_kv``,
              ``max_v_underrange_kv``, ``total_losses_mw``
            * ``delta_<key>`` for each monitoring metric

            and ``info["levers"]``, the lever metrics of *decision*
            (:func:`~tensio.process.objective.levers.metrics.member_lever_metrics`).
        """
        return self.process.get_score(decision=decision, step_with_metrics=step_with_metrics)

    def get_gradient(
            self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[Graph, dict]:
        """The gradient of the cost with respect to *decision* (:meth:`~tensio.process.TensioProcess.get_gradient`).

        A load flow that diverges at *decision* does not raise: the gradient is then the retreat toward the
        zero decision (the same code the single-descent runner uses).

        :param decision: Decision graph at which to evaluate the gradient.
        :param step_with_metrics: Whether this step collects metrics. Return metrics only when True.
        :param step: Training step (unused, kept for API compliance).
        :returns: ``(gradient, info)`` where *gradient* has the same structure as
            *decision* with ``feature_array`` fields replaced by gradient values, and
            ``info["compute_gradient"]`` contains (when ``step_with_metrics=True``) ``timings/gradient``, the
            seconds the gradient took, or, when the gradient is a retreat, ``retreat`` (``True``) and
            ``error``, the message of what failed. ``info`` is empty otherwise.
        """
        return self.process.get_gradient(decision=decision, step_with_metrics=step_with_metrics)

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

from collections.abc import Mapping

import pypowsybl.network as pn
from energnn.graph import Graph
from energnn.problem import Problem
from energnn_feature_store_client import ProblemMetadata

from .graphs import TensioGraphs, build_zero_decision
from .problem_io import CODE_VERSION, COMPONENTS, read_instance, read_metadata, write_instance
from .process import Levers, Loss, TensioProcess
from .process.objective.loss import LOSS_KEY, loss_section
from .training.lever_metrics import member_lever_metrics


class TensioProblem(TensioGraphs, Problem):
    """Tertiary Voltage Control problem compliant with the :class:`~energnn.problem.Problem` API.

    Wraps a :class:`~tensio.process.TensioProcess` instance and exposes the context
    graph, the zero-decision graph, and the score / gradient oracles expected
    by energnn trainers.

    :param process: Underlying simulation engine.
    :param context: Pre-computed context graph (output of :meth:`TensioProcess.extract_context`).
    :param zero_decision: Pre-computed zero decision graph (output of :func:`build_zero_decision`).
    :param metadata: Feature-store metadata of the instance, usually attached later by :meth:`set_metadata`.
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

    def set_metadata(self, *, name: str, config_id: str = "", filter_tags: dict | None = None) -> None:
        """Attach the feature-store :class:`ProblemMetadata` describing this instance.

        Called at dataset-build time before :meth:`~energnn_feature_store_client.FeatureStoreClient.
        register_instance`, which reads it via :meth:`get_metadata`. The context/decision shapes come
        from this instance; *filter_tags* (e.g. date, region) drive later dataset selection.

        :param name: Unique instance name (also the on-disk directory name under the dataset).
        :param config_id: Identifier of the build configuration that generated this instance.
        :param filter_tags: Tags used to select this instance into datasets.
        """
        self.metadata = ProblemMetadata(
            name=name,
            config_id=config_id,
            code_version=self.get_code_version(),
            context_shape=self.context.true_shape.to_jsonable_dict(),
            decision_shape=self.zero_decision.true_shape.to_jsonable_dict(),
            filter_tags=filter_tags or {},
        )

    def get_metadata(self):
        """Return the attached feature-store :class:`ProblemMetadata` (see :meth:`set_metadata`).

        :raises ValueError: If no metadata has been attached (call :meth:`set_metadata` first).
        """
        if self.metadata is None:
            raise ValueError("No metadata attached; call set_metadata(...) before get_metadata().")
        return self.metadata

    @classmethod
    def create(cls, network: pn.Network, *, levers: Levers | None = None, loss: Loss | None = None) -> "TensioProblem":
        """Build a :class:`TensioProblem` from a pypowsybl network; everything else is optional.

        ``TensioProblem.create(network)`` opens every linear shunt compensator, every
        secondary voltage control zone the network carries and the voltage setpoint of every regulating
        generator no zone drives to the tertiary control, and optimises every
        line, two-winding transformer and bus with the default cost function. The network is prepared
        **in place** and kept by the problem: pass a copy if the caller's network must stay untouched.

        To work on a part of a large network only, reduce it first
        (:func:`tensio.reduction.reduce_around`).

        :param network: The pypowsybl network.
        :param levers: What a decision acts on, e.g. ``Levers(controllable_shunts=[...],
            delta_shunt_factor=0.5)``: which shunts, zones and generators, and how a decision moves them
            (:class:`~tensio.process.Levers`). ``None`` = ``Levers()``.
        :param loss: The cost function, e.g. ``Loss(lambda_j=0.01, countries=["FR"])``: which lines,
            transformers and buses it optimises, and its weights (:class:`~tensio.process.Loss`).
            ``None`` = ``Loss()``.
        :returns: A fully initialised :class:`TensioProblem`.

        Both are descriptions: they are bound to the network here and left untouched, so the same ones
        can create several problems. A config file's sections map onto them with
        :meth:`Levers.from_config <tensio.process.Levers.from_config>` and ``Loss(**cfg["loss"])``, which
        is what :meth:`create_from_path` does.
        """
        return cls._from_process(TensioProcess.build(network=network, levers=levers, loss=loss))

    @classmethod
    def create_from_path(
            cls,
            *,
            network_path: str,
            lines_path: str | None = None,
            secondary_voltage_control_path: str | None = None,
            shunts_path: str | None = None,
            generators_path: str | None = None,
            cfg: Mapping | None = None,
    ) -> "TensioProblem":
        """Build a :class:`TensioProblem` from raw grid files (:meth:`create` on the loaded files).

        A CSV path left to ``None`` takes the family's default (every element the network has, and no line).

        :param network_path: Path to the network file (.xiidm).
        :param lines_path: Path to the *mise-hors-usage* CSV configuration file (lines: experimental, see
            :class:`~tensio.process.Levers`).
        :param secondary_voltage_control_path: Path to the secondary voltage control zones CSV configuration file.
        :param shunts_path: Path to the shunt compensator CSV configuration file.
        :param generators_path: Path to the CSV listing the generators whose voltage setpoint is controllable
            (column ``generator_id``).
        :param cfg: Optional mapping (a plain ``dict``, an OmegaConf config, ...) with any of the sections
            ``controllable_shunts``, ``controllable_lines``,
            ``controllable_secondary_voltage_control_zones``, ``controllable_generators`` and ``loss``, each
            holding keyword arguments
            of its component; a missing section or key takes the default.
        :returns: A fully initialised :class:`TensioProblem`.
        """
        process = TensioProcess.build_from_files(
            network_path=network_path,
            lines_path=lines_path,
            shunts_path=shunts_path,
            secondary_voltage_control_path=secondary_voltage_control_path,
            generators_path=generators_path,
            cfg=cfg,
        )
        return cls._from_process(process)

    @classmethod
    def _from_process(cls, process: TensioProcess) -> "TensioProblem":
        context = process.extract_context()
        return cls(process=process, context=context, zero_decision=build_zero_decision(context))

    @classmethod
    def load(cls, *, path: str) -> "TensioProblem":
        """Load an instance written by :meth:`save` (the ``.zip`` archive or its unpacked directory:
        :func:`~tensio.problem_io.read_instance`).

        :raises ValueError: If the on-disk code version is neither :data:`~tensio.problem_io.CODE_VERSION` nor
            an earlier one that is still read.
        """
        process, context, metadata = read_instance(path)
        return cls(process=process, context=context, zero_decision=build_zero_decision(context), metadata=metadata)

    @staticmethod
    def read_metadata(*, path: str) -> dict:
        """The ``metadata.json`` of a saved instance, without loading it (:func:`~tensio.problem_io.read_metadata`):
        format version, tensio version, creation date, network file, number of levers per family and the
        feature-store metadata if attached. From a ``.zip``, only that member is read."""
        return read_metadata(path)

    def save(self, *, path: str, iidm_format: str = "BIIDM") -> None:
        """Write this instance at *path* (:func:`~tensio.problem_io.write_instance`): a ``.zip`` archive when
        *path* ends in ``.zip``, else its unpacked directory. It holds ``metadata.json`` (:meth:`read_metadata`),
        the prepared network (``"BIIDM"`` by default, ``"JIIDM"`` or ``"XIIDM"``) and the objective, the lever
        families and the context."""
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

            and ``info["levers"]``, this member's lever metrics (:func:`tensio.training.lever_metrics.member_lever_metrics`).
        """
        score, info = self.process.get_score(decision=decision, get_info=step_with_metrics)
        if step_with_metrics:
            info["levers"] = member_lever_metrics(self.process.lever_metric_values(decision))
        return score, info

    def get_gradient(
            self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[Graph, dict]:
        """The gradient of the cost with respect to *decision* (:meth:`~tensio.process.TensioProcess.get_gradient`).

        :param decision: Decision graph at which to evaluate the gradient.
        :param step_with_metrics: Whether this step collects metrics. Return metrics only when True (and, by
            convention, only if the problem was built to produce them).
        :param step: Training step (unused, kept for API compliance).
        :returns: ``(gradient, info)`` where *gradient* has the same structure as
            *decision* with ``feature_array`` fields replaced by gradient values.
        """
        # The retreat on a diverged load flow lives in the shared TensioProcess.get_gradient — the same code
        # the single-descent runner uses.
        return self.process.get_gradient(decision=decision)

    def apply_run_config(self, run_cfg: dict) -> None:
        """Apply the run-time hyperparameters from a ``problem:`` config onto this (already built) problem.

        The network-dependent state — the objective's monitored-element SELECTION and each family's
        lever definitions (``df``) — is fixed at construction (dataset-build time). Everything else in
        the config is a plain scalar consumed at score / gradient / inject time: the objective cost
        weights (``epsilon_*``, ``lambda_*``) and, per family, the relaxation factors, ``beta`` and
        ``max_logit``. Re-applying them here is what lets a run re-select the objective on a *downloaded*
        instance without rebuilding the dataset.

        Only attributes that already exist are set, and ``None`` values are skipped, so build-only keys
        (``min_nominal_v``, the fictitious thresholds) and unset (null) knobs leave the as-built value
        in place. Ray-callable — the actor inherits it.
        """
        if not run_cfg:
            return

        def _set_existing(target, values: dict | None) -> None:
            for key, value in (values or {}).items():
                if value is not None and hasattr(target, key):
                    setattr(target, key, value)

        for key in COMPONENTS:  # the config keys are the process attribute names
            _set_existing(getattr(self.process, key), loss_section(run_cfg) if key == LOSS_KEY else run_cfg.get(key))

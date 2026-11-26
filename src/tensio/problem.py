# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

from energnn.graph import Graph
from energnn.problem import Problem
from omegaconf import DictConfig

from .graphs import TensioGraphs, build_zero_decision
from .problem_io import CODE_VERSION, COMPONENTS, read_instance, write_instance
from .process import TensioProcess
from .training.lever_metrics import member_lever_metrics


class TensioProblem(TensioGraphs, Problem):
    """Tertiary Voltage Control problem compliant with the :class:`~energnn.problem.Problem` API.

    Wraps a :class:`~tensio.process.TensioProcess` instance and exposes the context
    graph, the zero-decision graph, and the score / gradient oracles expected
    by energnn trainers.

    Metrics differ from the EnerGNN convention (info dict empty when ``step_with_metrics=False``):
    :meth:`get_score` always returns the load-flow status (``converged``, ``n_lf_iterations``) and
    :meth:`get_gradient` its ``timings`` or the ``retreat`` flag, whatever *step_with_metrics*;
    *context_metrics* plays the part of the ``return_metrics`` flag for the context only.

    :param process: Underlying simulation engine.
    :param context: Pre-computed context graph (output of :meth:`TensioProcess.extract_context`).
    :param zero_decision: Pre-computed zero decision graph (output of :func:`build_zero_decision`).
    :param context_metrics: If set, :meth:`get_context` returns the context statistics on a metrics step.
    """

    def __init__(
        self,
        *,
        process: TensioProcess,
        context: Graph | None,
        zero_decision: Graph | None,
        context_metrics: bool = False,
    ):
        self.process = process
        self.context = context
        self.zero_decision = zero_decision
        # Feature-store metadata, attached at dataset-build time via set_metadata (None until then).
        self.metadata = None
        self.context_metrics = context_metrics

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
        from energnn_feature_store_client import ProblemMetadata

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
    def create(
        cls,
        *,
        network_path: str,
        lines_path: str,
        secondary_voltage_control_path: str,
        shunts_path: str,
        cfg: DictConfig,
        reduce_border_hops: int | None = None,
        context_metrics: bool = False,
    ) -> "TensioProblem":
        """Build a :class:`TensioProblem` from raw grid files.

        :param network_path: Path to the network file (.xiidm).
        :param lines_path: Path to the *mise-hors-usage* CSV configuration file.
        :param secondary_voltage_control_path: Path to the secondary voltage control zones CSV configuration file.
        :param shunts_path: Path to the shunt compensator CSV configuration file.
        :param cfg: Hydra / OmegaConf configuration with cost-function parameters.
        :param reduce_border_hops: If set, reduce the raw network around the border of the monitored
            countries (``cfg.objective_function.countries``, required then): keep their voltage levels +
            foreign ones within this many hops, BEFORE preparation. Applied at build
            time only — a serialised instance already carries the reduced network, so the load path never
            re-applies it.
        :param context_metrics: If set, compute metrics on the context.
        :returns: A fully initialised :class:`TensioProblem`.
        """
        process = TensioProcess.build_from_files(
            network_path=network_path,
            lines_path=lines_path,
            shunts_path=shunts_path,
            secondary_voltage_control_path=secondary_voltage_control_path,
            cfg=cfg,
            reduce_border_hops=reduce_border_hops,
        )
        context = process.extract_context()
        zero_decision = build_zero_decision(context)
        return cls(process=process, context=context, zero_decision=zero_decision, context_metrics=context_metrics)

    @classmethod
    def load(cls, *, path: str, context_metrics: bool = False) -> "TensioProblem":
        """Load an instance written by :meth:`save` (a directory, or a zip of it: :func:`~tensio.problem_io.read_instance`).

        .. warning:: The instance state is read with :mod:`pickle`, which can run arbitrary code: only load
           instances from a trusted source.

        :param path: Directory or zip written by :meth:`save`.
        :param context_metrics: If set, compute metrics on the context (not saved with the instance).
        :raises ValueError: If the on-disk code version does not match :data:`~tensio.problem_io.CODE_VERSION`.
        """
        process, context, metadata = read_instance(path)
        problem = cls(process=process, context=context, zero_decision=build_zero_decision(context),
                      context_metrics=context_metrics)
        problem.metadata = metadata
        return problem

    def save(self, *, path: str, iidm_format: str = "JIIDM") -> None:
        """Write this instance into the directory *path* (:func:`~tensio.problem_io.write_instance`): the
        prepared network as gzipped IIDM (``"JIIDM"``, ``"BIIDM"`` or ``"XIIDM"``), the objective, the lever
        families, the context and the metadata if attached."""
        write_instance(path, process=self.process, context=self.context, metadata=self.metadata,
                       iidm_format=iidm_format)

    def get_score(self, *, decision: Graph, step_with_metrics: bool = False, step: int | None = None) -> tuple[float, dict]:
        """Evaluate the cost of *decision* by running an AC power flow.

        :param decision: Decision graph to inject and evaluate.
        :param step_with_metrics: Whether this step collects metrics. *info* is never empty: see below.
        :param step: Training step (unused, kept for API compliance).
        :returns: ``(score, info)``. ``info["compute_score"]`` always holds ``converged`` and
            ``n_lf_iterations``, or ``converged: False`` and ``error`` (score NaN) when the injection or
            the load flow raised. It also contains (when ``step_with_metrics=True``):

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
        :param step_with_metrics: Unused: *info* is the same on every step.
        :param step: Training step (unused, kept for API compliance).
        :returns: ``(gradient, info)`` where *gradient* has the same structure as
            *decision* with ``feature_array`` fields replaced by gradient values. ``info["compute_gradient"]``
            always holds ``timings``, or ``retreat: True`` and ``error`` when the gradient could not be
            computed and the retreat gradient was returned instead.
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
        ``alpha_reg``. Re-applying them here is what lets a run re-select the objective on a *downloaded*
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
            _set_existing(getattr(self.process, key), run_cfg.get(key))

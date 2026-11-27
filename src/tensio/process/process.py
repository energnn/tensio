# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import copy
import time

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph
from omegaconf import DictConfig
from pypowsybl import PyPowsyblError

from tensio.preparation import prepare_network

from ..conversion import TENSIO_INPUT_CONVERTER
from .gradient.adjoint import LoadFlowDiverged, decision_gradient
from .gradient.retreat import retreat_gradient
from .levers import ControllableLines, ControllableSecondaryVoltageControlZones, ControllableShunts
from .objective.function import SCORE_TERMS, ObjectiveFunction
from .objective.violations import count_violations
from .simulation import run_simulation


class TensioProcess:
    """Orchestrates the tertiary voltage control optimization loop.

    Ties together the network, the objective function, and the three families of
    controllable elements (shunt compensators, lines, secondary voltage control zones).  Exposes two
    core operations:

    * **score evaluation** – inject a decision into the network, run an AC
      load-flow, and return the scalar objective value (lower is better).
    * **gradient computation** – the gradient of the objective with respect to
      the decision deltas: JAX autodiff of the loss, one fused ``run_adjoint``
      for the AC power flow, JAX autodiff of each family's relaxation
      (:func:`~tensio.process.gradient.adjoint.decision_gradient`).

    A decision is a :class:`~energnn.graph.Graph` with one hyper-edge set per lever family (its ``key``,
    see :mod:`tensio.process`), ``feature_array`` of shape ``(n_levers, 1)``. A zero decision
    reproduces the initial network state.
    """

    def __init__(
        self,
        network: pn.Network,
        objective_function: ObjectiveFunction,
        controllable_shunts: ControllableShunts,
        controllable_lines: ControllableLines,
        controllable_secondary_voltage_control_zones: ControllableSecondaryVoltageControlZones,
    ):
        self.network = network
        self.objective_function = objective_function
        self.controllable_shunts = controllable_shunts
        self.controllable_lines = controllable_lines
        self.controllable_secondary_voltage_control_zones = controllable_secondary_voltage_control_zones
        self.families = (controllable_shunts, controllable_lines, controllable_secondary_voltage_control_zones)
        # Coefficient of the retreat toward the zero decision, ``retreat_scale·decision``, that get_gradient
        # returns when the load flow at a decision diverges or raises: ONE code path for run_descent, the
        # batch actors and the trainer.
        self.retreat_scale: float = 0.01
        # Dataset-wide padding targets for the gradient's jits (gradient.adjoint.decision_gradient), set by the
        # training loader from the dataset max shapes so the jitted loss/relaxation compile ONCE for the
        # whole run instead of once per network size. None -> per-call bucketing (single-problem callers).
        self.jit_pad_shapes: dict | None = None
        # Which decision the network is currently injected AND solved (converged) at, so get_gradient can
        # reuse the load flow a preceding get_score already ran at the same decision instead of solving it
        # again (see ensure_solved). None means "unknown / dirty": any injection resets it.
        self._solved_key: "tuple | None" = None
        self._solved_converged: bool = False
        self._solved_n_lf_iterations: float = float("nan")
        # Objective info at the zero decision, the reference of get_score's delta metrics (see _zero_decision_info).
        self._zero_info: dict | None = None

    @classmethod
    def build_from_files(
        cls, *, network_path: str, lines_path: str, shunts_path: str, secondary_voltage_control_path: str, cfg: DictConfig,
        reduce_border_hops: int | None = None,
    ) -> "TensioProcess":
        """Build a TensioProcess from on-disk files and a configuration object.

        Args:
            network_path: Path to the network file (any format supported by pypowsybl).
            lines_path:     CSV (semicolon-separated) listing the controllable lines.
            shunts_path:    CSV (semicolon-separated) listing the controllable shunts.
            secondary_voltage_control_path: CSV (semicolon-separated) listing the secondary voltage control zones.
            cfg:          Hydra / OmegaConf config with sub-configs for each component
                          (``controllable_shunts``, ``controllable_lines``,
                          ``controllable_secondary_voltage_control_zones``, ``objective_function``).
            reduce_border_hops: If set, reduce the raw network around the border of the monitored
                          countries (``cfg.objective_function.countries``, which must then be set) to keep
                          only their voltage levels + foreign ones within this many hops, *before*
                          preparation (see :func:`tensio.preparation._reduction.reduce_to_border`). ``None``
                          = no reduction.

        Returns:
            A fully initialised :class:`TensioProcess`.
        """
        # 1. Import files.
        network = pn.load(network_path)
        # 1b. Optional border reduction on the raw network, before preparation so everything
        # downstream (preparation, objective, controllables) sees the smaller network.
        if reduce_border_hops is not None:
            from tensio.preparation._reduction import reduce_to_border
            # The home area of the reduction IS the monitored area: one config key, so they cannot disagree.
            home_countries = cfg.objective_function.get("countries")
            if not home_countries:
                raise ValueError("reduce_border_hops is set but objective_function.countries is not: the border "
                                 "reduction needs the home countries to keep (e.g. countries: [FR])")
            reduce_to_border(network, home_countries=home_countries, n_hops=reduce_border_hops)
        lines_df = pd.read_csv(lines_path, sep=";")
        shunts_df = pd.read_csv(shunts_path, sep=";")
        zones_df = pd.read_csv(secondary_voltage_control_path, sep=";")

        # 2. Prepare network.
        network, zones_df, shunts_df, lines_df = prepare_network(
            network=network, secondary_voltage_control_df=zones_df, shunts_df=shunts_df, lines_df=lines_df)

        # 3. Build the lever families and the objective.
        return cls(
            network=network,
            controllable_shunts=ControllableShunts.build(network=network, shunts_df=shunts_df,
                                                         cfg=cfg.controllable_shunts),
            controllable_lines=ControllableLines.build(network=network, lines_df=lines_df, cfg=cfg.controllable_lines),
            controllable_secondary_voltage_control_zones=ControllableSecondaryVoltageControlZones.build(
                network=network, secondary_voltage_control_df=zones_df,
                cfg=cfg.controllable_secondary_voltage_control_zones),
            objective_function=ObjectiveFunction.build(network=network, cfg=cfg.objective_function),
        )

    def extract_context(self) -> Graph:
        """Convert the current network state into a Graph context for the GNN."""
        try:
            return TENSIO_INPUT_CONVERTER(
                network=self.network,
                controllable_shunts=self.controllable_shunts.df,
                controllable_lines=self.controllable_lines.df,
                controllable_zones=self.controllable_secondary_voltage_control_zones.df,
            )
        finally:
            # The converter switches the network to per-unit mode for the extraction; the
            # rest of the process (objective function, decision injections) reads and
            # writes the network in physical units.
            self.network.per_unit = False

    def get_score(self, *, decision: Graph, get_info: bool = False, report_node=None) -> tuple[float, dict]:
        """Inject *decision* and evaluate the objective.

        When ``get_info=True``, the delta metrics compare against the zero
        decision, solved by one extra AC load-flow on the first such call and
        kept until :meth:`invalidate`.

        Args:
            decision: Decision to evaluate.
            get_info: If True, populate ``infos["compute_score"]`` with per-term
                      breakdown, monitoring metrics, and delta keys comparing the
                      post-decision state against the zero decision.

        Returns:
            ``(score, infos)`` where ``infos["compute_score"]`` is a dict
            containing (when ``get_info=True``):

            * ``score``, ``line_overflow_score``, ``twt_overflow_score``,
              ``bus_voltage_score``, ``line_joule_score``, ``twt_joule_score``
            * ``delta_<key>`` for each of the above
            * ``other``: raw physical monitoring metrics
              (``n_line_violations``, ``max_line_overflow_pu``,
              ``n_twt_violations``, ``max_twt_overflow_pu``,
              ``n_bus_v_high``, ``n_bus_v_low``,
              ``max_v_overrange_kv``, ``max_v_underrange_kv``,
              ``total_losses_mw``)
            * ``delta_<key>`` for each monitoring metric

            A load flow that does not converge scores NaN. A decision whose injection or load flow
            pypowsybl rejects also scores NaN, with ``converged: False`` and the ``error`` instead of
            raising, so a metrics step of the training gradient survives to its retreat; any other
            exception is a bug and propagates.
        """
        infos = {}
        # Inject + one load flow (or reuse an existing solve at this decision), then evaluate the objective
        # on that already-solved network — precomputed_converged skips the objective's own load flow.
        try:
            baseline_info = self._zero_decision_info(decision, report_node) if get_info else None
            converged = self.ensure_solved(decision, report_node=report_node)
        except PyPowsyblError as exc:
            return float("nan"), {"compute_score": {"converged": False, "error": f"{type(exc).__name__}: {exc}"}}
        score, compute_info = self.objective_function(
            network=self.network, get_info=get_info, precomputed_converged=converged, report_node=report_node
        )
        compute_info["n_lf_iterations"] = self._solved_n_lf_iterations
        infos["compute_score"] = compute_info
        if get_info:
            for key in ("score", *SCORE_TERMS):
                compute_info[f"delta_{key}"] = compute_info[key] - baseline_info[key]
            for key, val in compute_info.get("other", {}).items():
                if key in baseline_info.get("other", {}):
                    compute_info[f"delta_{key}"] = val - baseline_info["other"][key]
        return score, infos

    def count_violations(self) -> int:
        """Total monitored violations on the current (already-solved) network state — no extra load
        flow. Call after :meth:`get_score` to report remaining violations per descent step."""
        return count_violations(self.objective_function, self.network)

    def lever_metric_values(self, decision: Graph) -> dict:
        """Physical lever values for the batch metrics, keyed by decision key (each family's ``metric_values``)."""
        return {f.key: f.metric_values(decision.hyper_edge_sets[f.key]) for f in self.families}

    def get_gradient(self, decision: Graph) -> tuple[Graph, dict]:
        """The gradient of the objective with respect to *decision*, shaped like *decision*.

        :func:`~tensio.process.gradient.adjoint.decision_gradient` raises
        :class:`~tensio.process.gradient.adjoint.LoadFlowDiverged` when the load flow at *decision*
        diverges; that, or a failure pypowsybl reports, becomes the retreat toward the zero decision,
        ``retreat_scale·decision``, and ``info["compute_gradient"]["retreat"]``: the one divergence path
        the descent and the trainer share. Any other exception is a bug and propagates.
        """
        t0 = time.perf_counter()
        try:
            gradient = decision_gradient(self, decision)
        except (LoadFlowDiverged, PyPowsyblError) as exc:
            gradient = retreat_gradient(
                decision, scale=self.retreat_scale)
            return gradient, {"compute_gradient": {"retreat": True, "error": f"{type(exc).__name__}: {exc}"}}
        return gradient, {"compute_gradient": {"timings": {"gradient": time.perf_counter() - t0}}}

    def _inject_decision(self, decision: Graph) -> None:
        # The network's lever state is about to change: any previously-solved operating point is stale, even
        # if an injection below raises halfway.
        self._solved_key = None
        self._solved_n_lf_iterations = float("nan")
        for f in self.families:
            f.inject_decision(decision.hyper_edge_sets[f.key], self.network)

    @staticmethod
    def _decision_key(decision: Graph) -> tuple:
        """A cheap, value-based fingerprint of a decision's lever settings — used to detect when the
        network is already injected + solved at this exact decision (so the second of get_score /
        get_gradient at the same decision can reuse the first's load flow)."""
        return tuple(
            (name, np.asarray(decision.hyper_edge_sets[name].feature_array).tobytes())
            for name in sorted(decision.hyper_edge_sets)
        )

    def invalidate(self) -> None:
        """Forget the solved operating point and the zero-decision reference, so the next score or gradient
        solves again. Call it after changing the network or the process configuration outside of a decision."""
        self._solved_key = None
        self._zero_info = None

    def _zero_decision_info(self, decision: Graph, report_node=None) -> dict:
        """The objective info at the zero decision shaped like *decision*: the reference of the delta
        metrics, solved on the first request and kept until :meth:`invalidate`."""
        if self._zero_info is None:
            zero = copy.deepcopy(decision)
            for hes in zero.hyper_edge_sets.values():
                hes.feature_array = np.zeros_like(np.asarray(hes.feature_array))
            converged = self.ensure_solved(zero, report_node=report_node)
            _, self._zero_info = self.objective_function(
                network=self.network, get_info=True, precomputed_converged=converged, report_node=report_node)
        return self._zero_info

    def ensure_solved(self, decision: Graph, report_node=None) -> bool:
        """Inject *decision* and run one AC load flow, UNLESS the network is already injected and solved
        (converged) at this exact decision — in which case reuse that operating point. This is what makes
        the descent's get_score and get_gradient at the same decision share a single load flow instead of
        each running its own. Returns whether the (new or reused) operating point converged.
        """
        key = self._decision_key(decision)
        if self._solved_key != key:
            self._inject_decision(decision)  # resets self._solved_key to None
            lf_metrics = {}
            self._solved_converged = run_simulation(self.network, report_node=report_node, metrics_out=lf_metrics)
            self._solved_n_lf_iterations = float(lf_metrics.get("n_lf_iterations", np.nan))
            self._solved_key = key
        return self._solved_converged

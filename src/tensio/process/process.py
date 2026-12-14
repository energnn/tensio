# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import time

import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph
from omegaconf import DictConfig

from ..conversion import TENSIO_INPUT_CONVERTER
from .objective.gradient import decision_gradient, retreat_gradient
from .objective.levers import ControllableLines, ControllableSecondaryVoltageControlZones, ControllableShunts
from .objective.levers.preparation import prepare_network
from .objective.loss import Loss, loss_section
from .objective.metrics import count_violations
from .objective.score import decision_score, ensure_solved, inject_decision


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
      (:func:`~tensio.process.objective.gradient.decision_gradient`).

    A decision is a :class:`~energnn.graph.Graph` with one hyper-edge set per lever family (its ``key``,
    see :mod:`tensio.process`), ``feature_array`` of shape ``(n_levers, 1)``. A zero decision
    reproduces the initial network state.
    """

    def __init__(
        self,
        network: pn.Network,
        loss: Loss,
        controllable_shunts: ControllableShunts,
        controllable_lines: ControllableLines,
        controllable_secondary_voltage_control_zones: ControllableSecondaryVoltageControlZones,
    ):
        self.network = network
        self.loss = loss
        self.controllable_shunts = controllable_shunts
        self.controllable_lines = controllable_lines
        self.controllable_secondary_voltage_control_zones = controllable_secondary_voltage_control_zones
        self.families = (controllable_shunts, controllable_lines, controllable_secondary_voltage_control_zones)
        # Coefficient of the retreat toward the zero decision, ``retreat_scale·decision``, that get_gradient
        # returns when the load flow at a decision diverges or raises: ONE code path for run_descent, the
        # batch actors and the trainer.
        self.retreat_scale: float = 0.01
        # Dataset-wide padding targets for the gradient's jits (objective.gradient.decision_gradient), set by the
        # training loader from the dataset max shapes so the jitted loss/relaxation compile ONCE for the
        # whole run instead of once per network size. None -> per-call bucketing (single-problem callers).
        self.jit_pad_shapes: dict | None = None
        # Which decision the network is currently injected AND solved (converged) at, so get_gradient can
        # reuse the load flow a preceding get_score already ran at the same decision instead of solving it
        # again (see _ensure_solved). None means "unknown / dirty" — any injection resets it.
        self._solved_key: "tuple | None" = None
        self._solved_converged: bool = False
        self._solved_n_lf_iterations: float = float("nan")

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
                          ``controllable_secondary_voltage_control_zones``, ``loss``).
            reduce_border_hops: If set, reduce the raw network around the border of the monitored
                          countries (``cfg.loss.countries``, which must then be set) to keep
                          only their voltage levels + foreign ones within this many hops, *before*
                          preparation (see :func:`tensio.reduction.reduce_to_border`). ``None``
                          = no reduction.

        Returns:
            A fully initialised :class:`TensioProcess`.
        """
        # 1. Import files.
        network = pn.load(network_path)
        # 1b. Optional border reduction on the raw network, before preparation so everything
        # downstream (preparation, objective, controllables) sees the smaller network.
        if reduce_border_hops is not None:
            from tensio.reduction import reduce_to_border
            # The home area of the reduction IS the monitored area: one config key, so they cannot disagree.
            home_countries = loss_section(cfg).get("countries")
            if not home_countries:
                raise ValueError("reduce_border_hops is set but loss.countries is not: the border "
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
            loss=Loss.build(network=network, cfg=loss_section(cfg)),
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
        """Inject *decision* and evaluate the objective (:func:`~tensio.process.objective.score.decision_score`)."""
        return decision_score(self, decision, get_info=get_info, report_node=report_node)

    def count_violations(self) -> int:
        """Total monitored violations on the current (already-solved) network state — no extra load
        flow. Call after :meth:`get_score` to report remaining violations per descent step."""
        return count_violations(self.loss, self.network)

    def lever_metric_values(self, decision: Graph) -> dict:
        """Physical lever values for the batch metrics, keyed by decision key (each family's ``metric_values``)."""
        return {f.key: f.metric_values(decision.hyper_edge_sets[f.key]) for f in self.families}

    def get_gradient(self, decision: Graph) -> tuple[Graph, dict]:
        """The gradient of the objective with respect to *decision*, shaped like *decision*.

        :func:`~tensio.process.objective.gradient.decision_gradient` raises when the load flow at *decision*
        diverges; that becomes the retreat toward the zero decision, ``retreat_scale·decision``, and
        ``info["compute_gradient"]["retreat"]`` — the one divergence path the descent and the trainer
        share.
        """
        t0 = time.perf_counter()
        try:
            gradient = decision_gradient(self, decision)
        except Exception as exc:  # noqa: BLE001 - any failure at this decision becomes the retreat
            gradient = retreat_gradient(
                decision, scale=self.retreat_scale)
            return gradient, {"compute_gradient": {"retreat": True, "error": f"{type(exc).__name__}: {exc}"}}
        return gradient, {"compute_gradient": {"timings": {"gradient": time.perf_counter() - t0}}}

    def _inject_decision(self, decision: Graph) -> None:
        inject_decision(self, decision)

    def _ensure_solved(self, decision: Graph, report_node=None) -> bool:
        return ensure_solved(self, decision, report_node=report_node)

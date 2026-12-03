# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import time
from collections.abc import Mapping

import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph

from ..conversion import TENSIO_INPUT_CONVERTER
from .objective.gradient import decision_gradient, retreat_gradient
from .objective.levers import (
    ControllableGenerators,
    ControllableLines,
    ControllableSecondaryVoltageControlZones,
    ControllableShunts,
    Levers,
)
from .objective.loss import Loss, loss_section
from .objective.metrics import count_violations
from .objective.score import decision_score, ensure_solved, inject_decision


class TensioProcess:
    """Orchestrates the tertiary voltage control optimization loop.

    Ties together the network, the objective function, and the four families of
    controllable elements (shunt compensators, lines, secondary voltage control zones, generator voltage
    setpoints).  Exposes two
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

    def __init__(self, network: pn.Network, loss: Loss, levers: Levers):
        self.network = network
        self.loss = loss
        #: The levers, tied to the network (:meth:`Levers.bound`).
        self.levers = levers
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

    # The lever families, by their key: what the gradient and the saved format address.
    @property
    def families(self) -> tuple:
        return self.levers.families

    @property
    def controllable_shunts(self) -> ControllableShunts:
        return self.levers.controllable_shunts

    @property
    def controllable_lines(self) -> ControllableLines:
        return self.levers.controllable_lines

    @property
    def controllable_secondary_voltage_control_zones(self) -> ControllableSecondaryVoltageControlZones:
        return self.levers.controllable_secondary_voltage_control_zones

    @property
    def controllable_generators(self) -> ControllableGenerators:
        return self.levers.controllable_generators

    def use_parameters(self, *, loss: Loss | None = None, levers: Levers | None = None) -> None:
        """Take the weights of *loss* (:meth:`Loss.take_weights`) and the relaxation parameters of *levers*
        (:meth:`Levers.take_parameters`), all of them: what a run chooses for an instance built earlier.
        The instance keeps its own selections (the elements the loss optimises, the levers a decision
        acts on), whatever those of *loss* and *levers*. ``None`` keeps the instance's own values."""
        if loss is not None:
            self.loss.take_weights(loss)
        if levers is not None:
            self.levers.take_parameters(levers)
        # A lever parameter changes what the same decision injects: the cached operating point is stale.
        self._solved_key = None

    @classmethod
    def build(cls, *, network: pn.Network, levers: Levers | None = None, loss: Loss | None = None) -> "TensioProcess":
        """Build a TensioProcess from an in-memory network. Only *network* is required.

        The network is prepared **in place** (controllable shunts connected, secondary voltage control
        zones imported, see :func:`tensio.process.objective.levers.preparation.prepare_network`) and kept by the process: pass a
        copy if the caller's network must stay untouched.

        Args:
            network: The pypowsybl network.
            levers:  What a decision acts on, e.g. ``Levers(controllable_shunts=[...],
                     delta_shunt_factor=0.5)``. ``None`` = ``Levers()``: every linear shunt compensator, every secondary voltage control zone the network carries and every
                     voltage-regulating generator no zone drives.
            loss:    The cost function, e.g. ``Loss(lambda_j=0.01, countries=["FR"])``. ``None`` =
                     ``Loss()``: every line, two-winding transformer and bus of the network.

        Both are descriptions, bound to the network here (:meth:`Levers.bound`, :meth:`Loss.bound`) and
        left untouched.

        Returns:
            A fully initialised :class:`TensioProcess`.
        """
        # The levers first: binding them prepares the network the loss then selects its elements on.
        levers = (Levers() if levers is None else levers).bound(network)
        return cls(network=network, levers=levers, loss=(Loss() if loss is None else loss).bound(network))

    @classmethod
    def build_from_files(
        cls,
        *,
        network_path: str,
        lines_path: str | None = None,
        shunts_path: str | None = None,
        secondary_voltage_control_path: str | None = None,
        generators_path: str | None = None,
        cfg: Mapping | None = None,
    ) -> "TensioProcess":
        """Build a TensioProcess from on-disk files: :meth:`build` on the loaded network, with the levers
        and the loss described by the CSVs and a config.

        Args:
            network_path: Path to the network file (any format supported by pypowsybl).
            lines_path:     CSV (semicolon-separated) listing the controllable lines (experimental, see
                            :class:`Levers`).
            shunts_path:    CSV (semicolon-separated) listing the controllable shunts.
            secondary_voltage_control_path: CSV (semicolon-separated) listing the secondary voltage control zones.
            generators_path: CSV (semicolon-separated) listing the controllable generators (``generator_id``).
            cfg:          Optional mapping (a plain ``dict``, an OmegaConf config, ...) with any of the
                          sections ``controllable_shunts``, ``controllable_lines``,
                          ``controllable_secondary_voltage_control_zones``, ``controllable_generators``
                          (:meth:`Levers.from_config`) and ``loss`` (keyword arguments of :class:`Loss`: selection filters and
                          weights). A missing section or key takes its default.

        A path left to ``None`` takes the family's default (:class:`Levers`: every element the network has,
        and no line).

        Returns:
            A fully initialised :class:`TensioProcess`.
        """
        def read(path: str | None, default: bool = True) -> "pd.DataFrame | bool":
            return default if path is None else pd.read_csv(path, sep=";")

        levers = Levers.from_config(
            cfg,
            controllable_shunts=read(shunts_path),
            controllable_lines=read(lines_path, default=False),
            controllable_secondary_voltage_control_zones=read(secondary_voltage_control_path),
            controllable_generators=read(generators_path),
        )
        return cls.build(network=pn.load(network_path), levers=levers, loss=Loss(**loss_section(cfg)))

    def extract_context(self) -> Graph:
        """Convert the current network state into a Graph context for the GNN."""
        try:
            return TENSIO_INPUT_CONVERTER(
                network=self.network,
                controllable_shunts=self.controllable_shunts.df,
                controllable_lines=self.controllable_lines.df,
                controllable_zones=self.controllable_secondary_voltage_control_zones.df,
                controllable_generators=self.controllable_generators.df,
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
        return self.levers.metric_values(decision)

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

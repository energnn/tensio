# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import logging
import time

import pypowsybl.network as pn
from energnn.graph import Graph

from ..conversion import TENSIO_INPUT_CONVERTER
from .objective.gradient import decision_gradient
from .objective.levers import (
    ControllableGenerators,
    ControllableLines,
    ControllableSecondaryVoltageControlZones,
    ControllableShunts,
    LeverParameters,
    Levers,
    LeverSelection,
)
from .objective.loss import Loss, LossParameters, LossSelection
from .objective.loss.metrics import count_violations
from .objective.score import decision_score
from .objective.simulation import Simulation, SimulationParameters

logger = logging.getLogger("tensio")


class TensioProcess:
    """The tertiary voltage control process of a network: the network and the three blocks a decision goes
    through, in this order.

    * :attr:`levers` turn the decision into physical actions on the network, over four families of
      controllable elements (shunt compensators, lines, secondary voltage control zones, generator voltage
      setpoints);
    * :attr:`simulation` solves the network with an AC load flow;
    * :attr:`loss` reads what the solved network costs.

    It exposes the two operations that chain them:

    * **score evaluation** – the chain forward: inject, solve, read; the scalar objective value (lower is
      better);
    * **gradient computation** – the chain backward, the gradient of the objective with respect to the
      decision deltas: JAX autodiff of the loss, the simulation's adjoint (one fused ``run_adjoint`` for
      the AC power flow), JAX autodiff of each family's relaxation
      (:func:`~tensio.process.objective.gradient.decision_gradient`).

    A decision is a :class:`~energnn.graph.Graph` with one hyper-edge set per lever family (its ``key``,
    see :mod:`tensio.process`), ``feature_array`` of shape ``(n_levers, 1)``. A zero decision
    reproduces the initial network state.
    """

    def __init__(self, network: pn.Network, levers: Levers, simulation: Simulation, loss: Loss):
        self.network = network
        #: The levers, tied to the network (:meth:`Levers.build`).
        self.levers = levers
        #: The simulation, which also knows which decision the network is solved at.
        self.simulation = simulation
        #: The loss, tied to the network (:meth:`Loss.build`).
        self.loss = loss
        # Dataset-wide padding targets for the gradient's jits (objective.gradient.decision_gradient), set by the
        # training loader from the dataset max shapes so the jitted loss/relaxation compile ONCE for the
        # whole run instead of once per network size. None -> per-call bucketing (single-problem callers).
        self.jit_pad_shapes: dict | None = None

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

    def use_parameters(self, *, lever_parameters: LeverParameters | None = None,
                       simulation_parameters: SimulationParameters | None = None,
                       loss_parameters: LossParameters | None = None) -> None:
        """Replace the parameters of the levers (:attr:`Levers.parameters`), of the simulation
        (:attr:`Simulation.parameters`) and of the loss (:attr:`Loss.parameters`), all of a block's at once:
        what a run chooses for an instance built earlier. The instance keeps its selections (the levers a
        decision acts on, the elements the loss optimises), which parameters cannot carry. ``None`` keeps
        the instance's own values.

        :raises TypeError: If one is not of its block's type; nothing is replaced then.
        """
        given = [(self.levers, lever_parameters, LeverParameters),
                 (self.simulation, simulation_parameters, SimulationParameters),
                 (self.loss, loss_parameters, LossParameters)]
        given = [(block, parameters, cls) for block, parameters, cls in given if parameters is not None]
        for _, parameters, cls in given:
            if not isinstance(parameters, cls):
                raise TypeError(f"Expected {cls.__name__}, got {parameters!r}")
        for block, parameters, _ in given:
            block.parameters = parameters

    @classmethod
    def build(cls, *, network: pn.Network, lever_selection: LeverSelection | None = None,
              lever_parameters: LeverParameters | None = None,
              simulation_parameters: SimulationParameters | None = None,
              loss_selection: LossSelection | None = None,
              loss_parameters: LossParameters | None = None) -> "TensioProcess":
        """Build a TensioProcess from an in-memory network. Only *network* is required.

        The network is prepared **in place** (controllable shunts connected, secondary voltage control
        zones imported, see :func:`tensio.process.objective.levers.preparation.prepare_network`) and kept by the process: pass a
        copy if the caller's network must stay untouched.

        Args:
            network: The pypowsybl network.
            lever_selection:  Which elements a decision acts on. ``None`` = ``LeverSelection()``: every
                              linear shunt compensator, every secondary voltage control zone the network
                              carries and every voltage-regulating generator no zone drives.
            lever_parameters: How a decision moves them. ``None`` = ``LeverParameters()``.
            simulation_parameters: The parameters of the simulation. ``None`` = ``SimulationParameters()``.
            loss_selection:   Which elements the loss optimises. ``None`` = ``LossSelection()``: every
                              line, two-winding transformer and bus of the network.
            loss_parameters:  The dead-bands and weights of the loss. ``None`` = ``LossParameters()``.

        The five are descriptions, left untouched: :meth:`Levers.build` and :meth:`Loss.build` tie theirs
        to the network.

        Returns:
            A fully initialised :class:`TensioProcess`.
        """
        # The levers first: building them prepares the network the loss then selects its elements on.
        levers = Levers.build(network, lever_selection, lever_parameters)
        return cls(network=network, levers=levers, simulation=Simulation(simulation_parameters),
                   loss=Loss.build(network, loss_selection, loss_parameters))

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

    def get_score(self, *, decision: Graph, step_with_metrics: bool = False, report_node=None) -> tuple[float, dict]:
        """Inject *decision* and evaluate the objective (:func:`~tensio.process.objective.score.decision_score`)."""
        return decision_score(self, decision, step_with_metrics=step_with_metrics, report_node=report_node)

    def count_violations(self) -> int:
        """Total monitored violations on the current (already-solved) network state — no extra load
        flow. Call after :meth:`get_score` to report remaining violations per descent step."""
        return count_violations(self.loss, self.network)

    def lever_metric_values(self, decision: Graph) -> dict:
        """Physical lever values for the batch metrics, keyed by decision key (each family's ``metric_values``)."""
        return self.levers.metric_values(decision)

    def get_gradient(self, decision: Graph, *, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        """The gradient of the objective with respect to *decision*, shaped like *decision*.

        :func:`~tensio.process.objective.gradient.decision_gradient` raises when the load flow at *decision*
        diverges; the simulation then sends back its retreat toward the zero decision,
        ``retreat_scale·decision`` (:meth:`Simulation.retreat_gradient
        <tensio.process.objective.simulation.Simulation.retreat_gradient>`): the one divergence path the
        descent and the trainer share. What failed is logged as a warning at every step.

        With ``step_with_metrics=True``, ``info["compute_gradient"]`` holds ``timings/gradient``, the seconds
        the gradient took, or, for a retreat, ``retreat`` (``True``) and ``error``, the message of what failed;
        ``info`` is empty otherwise.
        """
        t0 = time.perf_counter()
        try:
            gradient = decision_gradient(self, decision)
        except Exception as exc:  # noqa: BLE001 - any failure at this decision becomes the retreat
            gradient = self.simulation.retreat_gradient(decision)
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("gradient failed, retreating toward the zero decision: %s", error)
            info = {"retreat": True, "error": error}
        else:
            info = {"timings": {"gradient": time.perf_counter() - t0}}
        return gradient, {"compute_gradient": info} if step_with_metrics else {}

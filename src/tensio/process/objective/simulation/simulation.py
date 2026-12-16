# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The simulation of a network: its AC load flow and the adjoint of that load flow."""
import copy

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph

from .adjoint import run_adjoint_fused
from .loadflow import run_simulation
from .parameters import SimulationParameters


class Simulation:
    """The simulation, the second of the objective's three blocks: between the levers, which inject a
    decision into the network, and the loss, which reads what the solved network costs.

    It remembers what the network is solved at (:attr:`solved_at`), so that a score and a gradient at the same
    decision share one load flow.

    :param parameters: The simulation's parameters, ``None`` = their defaults.
    """

    def __init__(self, parameters: SimulationParameters | None = None):
        self.parameters = SimulationParameters() if parameters is None else parameters
        #: What the network is injected and solved at (:meth:`run` with ``at``), ``None`` when unknown.
        self.solved_at: tuple | None = None
        #: Whether the load flow at :attr:`solved_at` converged, and its number of iterations.
        self.converged: bool = False
        self.n_iterations: float = float("nan")

    @property
    def parameters(self) -> SimulationParameters:
        """The simulation's parameters. Setting them replaces all of them."""
        return self._parameters

    @parameters.setter
    def parameters(self, parameters: SimulationParameters) -> None:
        if not isinstance(parameters, SimulationParameters):
            raise TypeError(f"Expected SimulationParameters, got {parameters!r}")
        self._parameters = parameters

    def invalidate(self) -> None:
        """Forget what the network is solved at: what is injected in it is about to change."""
        self.solved_at = None
        self.n_iterations = float("nan")

    def run(self, network: pn.Network, *, at: tuple | None = None, report_node=None) -> bool:
        """One AC load flow of *network* as it is; returns whether it converged.

        :param at: The key of what the levers just injected, recorded with the result as :attr:`solved_at`.
            ``None`` records nothing.
        :param report_node: Optional pypowsybl ``ReportNode`` to capture the load flow's OLF trace (outer-loop
            / Newton-Raphson messages), e.g. to diagnose a divergence.
        """
        metrics: dict = {}
        converged = run_simulation(network, report_node=report_node, metrics_out=metrics)
        if at is not None:
            self.converged = converged
            self.n_iterations = float(metrics.get("n_lf_iterations", np.nan))
            self.solved_at = at
        return converged

    def adjoint(self, network: pn.Network, bus_index: pd.Index, branch_index: pd.Index, families: list,
                ybar: tuple) -> dict[str, np.ndarray]:
        """The cotangents *ybar* of the monitored outputs contracted through the solved load flow:
        ``{family name: d(score)/d(physical variable)}``, all the families in ONE adjoint
        (:func:`~tensio.process.objective.simulation.adjoint.run_adjoint_fused`)."""
        return run_adjoint_fused(network, bus_index, branch_index, families, ybar)

    def retreat_gradient(self, decision: Graph) -> Graph:
        """The gradient to use when the load flow at *decision* fails (:class:`SimulationParameters`)."""
        return retreat_gradient(decision, scale=self.parameters.retreat_scale)


def retreat_gradient(decision: Graph, scale: float = 1.0) -> Graph:
    """Surrogate gradient ``scale·decision`` that retreats *decision* toward the zero decision.

    Under the SGD update ``decision -= lr·grad`` it moves the decision toward the zero decision (all zeros:
    the network's own lever state, a feasible reference) instead of dead-ending on a diverged operating
    point. This is what lets a descent, or a training step, continue past a member whose physics blew up.
    The effective retreat step is ``lr·scale·decision``: with ``lr·scale = 1`` it steps all the way to zero
    (more overshoots it), and *scale* tunes that independently of the learning rate.
    """
    grad = copy.deepcopy(decision)
    for hes in grad.hyper_edge_sets.values():
        hes.feature_array = scale * np.asarray(hes.feature_array, dtype=float)
    return grad

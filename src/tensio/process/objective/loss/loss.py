# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The loss: its terms, written once for the score (numpy) and its gradient (``jax.grad``), and
:class:`Loss`, which holds what a problem optimises (the monitored elements, the weights) and evaluates the
score on a solved network.

The terms are

Over the *monitored outputs* — bus voltages ``v`` (kV), branch currents ``i1/i2`` (A) and active powers
``p1/p2`` (MW), lines then 2WTs — with ``xp`` the array module, ``numpy`` for the score and ``jax.numpy``
for the gradient. A lower score is better; every term is non-negative and a NaN reading (a diverged load
flow) contributes nothing:

* voltage dead-band ``Σ relu(v_norm-(1-eps_v))² + relu(eps_v-v_norm)²``, ``v_norm = (v-v_min)/(v_max-v_min)``
* current overload  ``Σ relu(i1/L1-(1-eps_i))² + relu(i2/L2-(1-eps_i))²``, ``L`` the permanent limits
* Joule losses      ``Σ |p1 + p2|`` (MW), weighted small: it only separates equally compliant states

The reverse-mode seeds ``dL/dy`` are the cotangents pypowsybl ``run_adjoint`` contracts into
``d(score)/d(lever)`` (:mod:`tensio.process.objective.simulation.adjoint`).
"""
from __future__ import annotations

import logging
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pypowsybl.network as pn

from ..jit_padding import as_scalar, pad1d, target_len
from ..simulation import run_simulation
from .parameters import LossParameters
from .selection import LossSelection, MonitoredElements

logger = logging.getLogger("tensio")


def voltage_term(v, v_min, v_max, epsilon_v, xp=jnp):
    v_norm = (v - v_min) / (v_max - v_min)
    return xp.nansum(xp.maximum(v_norm - (1.0 - epsilon_v), 0.0) ** 2 + xp.maximum(epsilon_v - v_norm, 0.0) ** 2)


def current_term(i1, i2, lim1, lim2, epsilon_i, xp=jnp):
    return xp.nansum(xp.maximum(i1 / lim1 - (1.0 - epsilon_i), 0.0) ** 2
                     + xp.maximum(i2 / lim2 - (1.0 - epsilon_i), 0.0) ** 2)


def joule_term(p1, p2, xp=jnp):
    return xp.nansum(xp.abs(p1 + p2))


def tensio_loss(v, i1, i2, p1, p2, *, v_min, v_max, lim1, lim2,
             epsilon_v: float, epsilon_i: float, lambda_v: float, lambda_i: float, lambda_j: float):
    """Scalar objective over the monitored outputs (:meth:`Loss.monitored_outputs` order)."""
    return (lambda_v * voltage_term(v, v_min, v_max, epsilon_v)
            + lambda_i * current_term(i1, i2, lim1, lim2, epsilon_i)
            + lambda_j * joule_term(p1, p2))


def loss_cotangents(v, i1, i2, p1, p2, **kwargs):
    """``dL/d(v, i1, i2, p1, p2)``, the reverse-mode seeds for ``run_adjoint``. NaNs (diverged readings,
    NaN padding) are zeroed."""
    grads = jax.grad(tensio_loss, argnums=(0, 1, 2, 3, 4))(v, i1, i2, p1, p2, **kwargs)
    return tuple(jnp.nan_to_num(g) for g in grads)


#: The score's terms, in ``infos["compute_score"]``: score = λ_i·(the two overflows) + λ_v·voltage + λ_j·(the two Joules).
SCORE_TERMS = ("line_overflow_score", "twt_overflow_score", "bus_voltage_score", "line_joule_score", "twt_joule_score")


class Loss:
    """The loss of a network, the last of the objective's three blocks: over the monitored elements (lines,
    2WTs and buses of the optimised voltage levels), after the AC load flow.

    ``score = λ_i·(line + twt current overload) + λ_v·bus voltage dead-band + λ_j·(line + twt Joule losses)``,
    its terms defined once above (shared with the gradient). Lower is better. With
    ``step_with_metrics=True`` it also returns the per-term breakdown and the monitoring metrics (violation counts,
    extreme values, total losses: :func:`~tensio.process.objective.loss.metrics.monitoring_metrics`) of the same load flow.

    It holds the two halves of its description, tied to the network: the tables its
    :class:`~tensio.process.objective.loss.selection.LossSelection` chose (``lines_to_optimize``,
    ``twt_to_optimize`` and ``bus_to_optimize`` enter the score, ``lines_excluded`` and ``twt_excluded`` are
    only reported), and its :attr:`parameters`. :meth:`build` makes it from that description, which
    :meth:`TensioProblem.create <tensio.problem.TensioProblem.create>` does.

    :param elements: The tables of the monitored elements (:meth:`LossSelection.select
        <tensio.process.objective.loss.selection.LossSelection.select>`).
    :param parameters: The dead-bands and weights, ``None`` = their defaults.
    """

    def __init__(self, elements: MonitoredElements, parameters: LossParameters | None = None):
        self.lines_to_optimize = elements.lines_to_optimize
        self.twt_to_optimize = elements.twt_to_optimize
        self.bus_to_optimize = elements.bus_to_optimize
        self.lines_excluded = elements.lines_excluded
        self.twt_excluded = elements.twt_excluded
        self.parameters = LossParameters() if parameters is None else parameters

    @classmethod
    def build(cls, network: pn.Network, selection: LossSelection | None = None,
              parameters: LossParameters | None = None) -> Loss:
        """The loss over the elements *selection* chooses on *network* (``None`` = all of them), with
        *parameters* (``None`` = their defaults)."""
        selection = LossSelection() if selection is None else selection
        if not isinstance(selection, LossSelection):
            raise TypeError(f"Expected a LossSelection to choose the monitored elements, got {selection!r}")
        return cls(selection.select(network), parameters)

    @property
    def parameters(self) -> LossParameters:
        """The dead-bands and weights. Setting them replaces all of them and leaves the monitored elements
        as they are."""
        return self._parameters

    @parameters.setter
    def parameters(self, parameters: LossParameters) -> None:
        if not isinstance(parameters, LossParameters):
            raise TypeError(f"Expected LossParameters, got {parameters!r}")
        self._parameters = parameters

    def __call__(
        self,
        network: pn.Network,
        step_with_metrics: bool = False,
        precomputed_converged: bool | None = None,
        report_node=None
    ) -> tuple[float, dict]:
        """Run an AC load-flow and evaluate the objective on *network*.

        Args:
            network:               Network to evaluate (mutated in-place by the load-flow).
            step_with_metrics:     If True, return a populated info dict; otherwise return ``{}``.
            precomputed_converged: If not None, skip the load-flow entirely and use this
                                   convergence flag (caller has already run an LF, e.g.
                                   via the async path, and set the working variant).
            report_node: Optional pypowsybl ``ReportNode`` to capture the load-flow's OLF
                trace (outer-loop / Newton-Raphson messages), e.g. to diagnose divergence.

        Returns:
            ``(score, infos)`` where ``infos`` contains (when ``step_with_metrics=True``):
            ``converged``, ``score``, per-term scores, and ``"other"`` with
            raw physical monitoring metrics.
        """
        # 1. Run an AC simulation (unless caller already did and passed the result).
        if precomputed_converged is None:
            converged = run_simulation(network, report_node=report_node)
        else:
            converged = precomputed_converged

        # 2. The loss terms over the monitored outputs (the gradient's own definition).
        v, lines, twt = self.read_outputs(network)
        terms = {
            "line_overflow_score": self._current(lines, self.lines_to_optimize),
            "twt_overflow_score": self._current(twt, self.twt_to_optimize),
            "bus_voltage_score": float(voltage_term(v, *self.voltage_limits(), self.parameters.epsilon_v, xp=np)),
            "line_joule_score": float(joule_term(lines.p1.to_numpy(), lines.p2.to_numpy(), xp=np)),
            "twt_joule_score": float(joule_term(twt.p1.to_numpy(), twt.p2.to_numpy(), xp=np)),
        }
        score = (
            self.parameters.lambda_i * (terms["line_overflow_score"] + terms["twt_overflow_score"])
            + self.parameters.lambda_v * terms["bus_voltage_score"]
            + self.parameters.lambda_j * (terms["line_joule_score"] + terms["twt_joule_score"])
        )

        if step_with_metrics:
            from .metrics import monitoring_metrics  # it imports this module's terms

            infos = {
                "converged": converged,
                **terms,
                "score": score,
                "other": monitoring_metrics(self, v, lines, twt),
            }
        else:
            # Always surface convergence (a cheap bool) even on the light path, so
            # callers (e.g. the descent loop) can detect and reject a step whose
            # load-flow diverged — otherwise the nansum-based score silently
            # collapses a diverged state to 0.0 and looks like a perfect solution.
            infos = {"converged": converged}
        return score, infos

    def read_outputs(self, network: pn.Network) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
        """The monitored outputs at the solved state: bus voltages (kV), line and 2WT currents (A) and
        active powers (MW), no load flow.

        A monitored bus the decision left with nothing connected (its lines all opened) is no longer a bus of
        the network: it reads NaN, like a bus cut off from the main component, so the score leaves it out."""
        attributes = ["i1", "i2", "p1", "p2"]
        v = network.get_buses(attributes=["v_mag"]).v_mag.reindex(self.bus_to_optimize.index).to_numpy()
        lines = network.get_lines(attributes=attributes).loc[self.lines_to_optimize.index]
        twt = network.get_2_windings_transformers(attributes=attributes).loc[self.twt_to_optimize.index]
        return v, lines, twt

    def voltage_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self.bus_to_optimize.low_voltage_limit.to_numpy(), self.bus_to_optimize.high_voltage_limit.to_numpy()

    @staticmethod
    def current_limits(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return table.permanent_limit_1.to_numpy(), table.permanent_limit_2.to_numpy()

    def _current(self, branches: pd.DataFrame, table: pd.DataFrame) -> float:
        return float(current_term(branches.i1.to_numpy(), branches.i2.to_numpy(), *self.current_limits(table),
                                  self.parameters.epsilon_i, xp=np))

    def monitored_outputs(self, network: pn.Network) -> tuple[np.ndarray, ...]:
        """``(v, i1, i2, p1, p2)`` at the solved state, branches as lines then 2WTs: the inputs of
        :func:`~tensio.process.objective.loss.tensio_loss`, aligned with :meth:`loss_constants`."""
        v, lines, twt = self.read_outputs(network)
        def cat(a):
            return np.concatenate([lines[a].to_numpy(), twt[a].to_numpy()])
        return v, cat("i1"), cat("i2"), cat("p1"), cat("p2")

    def loss_constants(self) -> dict:
        """The keyword arguments :func:`~tensio.process.objective.loss.tensio_loss` needs besides the outputs."""
        v_min, v_max = self.voltage_limits()
        lim = pd.concat([self.lines_to_optimize, self.twt_to_optimize])
        lim1, lim2 = self.current_limits(lim)
        return dict(v_min=v_min, v_max=v_max, lim1=lim1, lim2=lim2, **asdict(self.parameters))


@jax.jit
def _loss_cotangents_jit(v, i1, i2, p1, p2, v_min, v_max, lim1, lim2,
                         epsilon_v, epsilon_i, lambda_v, lambda_i, lambda_j):
    """ybar = dL/dy, jitted with the loss constants passed as ARGS (not baked): loss_constants rebuilds
    those arrays every step, so baking them (the plain loss_cotangents(**consts) form) keys a fresh
    compilation each step and leaks. As explicit args the trace is stable -> compiled once, reused."""
    return loss_cotangents(v, i1, i2, p1, p2, v_min=v_min, v_max=v_max, lim1=lim1, lim2=lim2,
                           epsilon_v=epsilon_v, epsilon_i=epsilon_i,
                           lambda_v=lambda_v, lambda_i=lambda_i, lambda_j=lambda_j)


def output_cotangents(obj: Loss, network: pn.Network, pad: dict) -> tuple[np.ndarray, ...]:
    """``ybar = dL/dy`` at the network's warm converged state: the physics forward (one raw read) then the
    jitted autodiff of :func:`tensio_loss`: the first link of the gradient's chain rule
    (:mod:`tensio.process.objective.gradient`).

    Pads the reading lengths to a stable target so the jit compiles once instead of once per network size
    (jax.jit caches per shape and never evicts). Prefers the dataset-wide max (``pad``, from
    ``process.jit_pad_shapes``) -> ONE compile. Readings are padded with NaN (-> 0 cotangent via
    nansum/nan_to_num) and the limits with finite placeholders; each cotangent is sliced back to its real
    length before the adjoint.
    """
    consts = obj.loss_constants()
    v, i1, i2, p1, p2 = obj.monitored_outputs(network)
    n_bus, n_br = v.shape[0], i1.shape[0]
    nb, nbr = target_len(n_bus, pad.get("n_bus")), target_len(n_br, pad.get("n_branch"))
    ybar_p = _loss_cotangents_jit(
        pad1d(v, nb, np.nan), pad1d(i1, nbr, np.nan), pad1d(i2, nbr, np.nan),
        pad1d(p1, nbr, np.nan), pad1d(p2, nbr, np.nan),
        pad1d(consts["v_min"], nb, 0.0), pad1d(consts["v_max"], nb, 1.0),
        pad1d(consts["lim1"], nbr, 1.0), pad1d(consts["lim2"], nbr, 1.0),
        *(as_scalar(consts[k]) for k in ("epsilon_v", "epsilon_i", "lambda_v", "lambda_i", "lambda_j")))
    return (np.asarray(ybar_p[0])[:n_bus],) + tuple(np.asarray(ybar_p[k])[:n_br] for k in range(1, 5))

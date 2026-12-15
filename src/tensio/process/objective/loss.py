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

import copy
import logging
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pypowsybl.network as pn

from .jit_padding import as_scalar, pad1d, target_len
from .selection import select_monitored_elements
from .simulation import run_simulation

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


#: The config section of the loss, and the name it had before the loss was renamed.
LOSS_KEY = "loss"
_LEGACY_LOSS_KEY = "objective_function"
_legacy_warned = False


def loss_section(cfg: Mapping | None) -> Mapping:
    """The ``loss`` section of a config, ``{}`` when absent. The section's former name,
    ``objective_function``, is still read, with a warning; giving both is an error."""
    global _legacy_warned
    cfg = cfg or {}
    section, legacy = cfg.get(LOSS_KEY), cfg.get(_LEGACY_LOSS_KEY)
    if legacy:
        if section:
            raise ValueError(f"Both {LOSS_KEY!r} and its former name {_LEGACY_LOSS_KEY!r} are in the config: keep {LOSS_KEY!r}")
        if not _legacy_warned:
            _legacy_warned = True
            logger.warning("The config section %r is now named %r: rename it.", _LEGACY_LOSS_KEY, LOSS_KEY)
        return legacy
    return section or {}


def _empty_like(table) -> pd.DataFrame | None:
    """No excluded element, for a selection given as a table; ``None`` (resolved by ``bound``) otherwise."""
    return table.iloc[:0] if isinstance(table, pd.DataFrame) else None


class Loss:
    """The objective after an AC load flow, over the monitored elements: lines, 2WTs and buses of the
    optimised voltage levels.

    ``score = λ_i·(line + twt current overload) + λ_v·bus voltage dead-band + λ_j·(line + twt Joule losses)``,
    its terms defined once above (shared with the gradient). Lower is better. With
    ``step_with_metrics=True`` it also returns the per-term breakdown and the monitoring metrics (violation counts,
    extreme values, total losses: :func:`~tensio.process.objective.metrics.monitoring_metrics`) of the same load flow.
    """

    #: The weights, which a run may still change once the loss is tied to a network (:meth:`take_weights`);
    #: everything else is its selection.
    WEIGHTS = ("epsilon_i", "epsilon_v", "lambda_i", "lambda_v", "lambda_j")

    def __init__(
        self,
        lines_to_optimize: pd.DataFrame | Sequence[str] | None = None,
        twt_to_optimize: pd.DataFrame | Sequence[str] | None = None,
        bus_to_optimize: pd.DataFrame | Sequence[str] | None = None,
        epsilon_i: float = 0.05,
        epsilon_v: float = 0.05,
        lambda_i: float = 1.0,
        lambda_v: float = 1.0,
        lambda_j: float = 1.0,
        lines_excluded: pd.DataFrame | None = None,
        twt_excluded: pd.DataFrame | None = None,
        *,
        min_nominal_v: float = 0.0,
        countries: Sequence[str] | None = None,
        exclude_voltage_level_id_regex: str | None = None,
        exclude_branches_near_fictitious_injection: bool = True,
        fictitious_p0_threshold: float = 10.0,
        fictitious_q0_threshold: float = 10.0,
    ):
        """
        :param lines_to_optimize: The lines the score optimises. ``None`` = every line of the network
            (:func:`~.selection.select_monitored_elements` with its defaults); or a list of line ids; or the
            table itself, indexed by line id with ``permanent_limit_1`` / ``permanent_limit_2``.
        :param twt_to_optimize: The same for the two-winding transformers.
        :param bus_to_optimize: The same for the buses (bus-view ids); as a table, indexed by bus id with
            ``low_voltage_limit`` / ``high_voltage_limit``.
        :param epsilon_i: Dead-band of the current term, as a fraction of the permanent limit.
        :param epsilon_v: Dead-band of the voltage term, as a fraction of the voltage range.
        :param lambda_i: Weight of the current overloads.
        :param lambda_v: Weight of the voltage dead-band.
        :param lambda_j: Weight of the Joule losses.
        :param lines_excluded: Lines monitored but NOT optimised: reported by
            :mod:`tensio.process.objective.metrics`, absent from every score term and from the
            sensitivity factor matrix. ``None`` = the ones the default selection splits off when
            *lines_to_optimize* is ``None``, nothing otherwise.
        :param twt_excluded: The same for the two-winding transformers.
        :param min_nominal_v: Filter of the selections left to ``None``: keep the voltage levels whose
            nominal voltage (kV) exceeds this. 0 = all.
        :param countries: Filter: keep only the substations of these countries (ISO codes as pypowsybl
            reports them, e.g. ``["FR"]``). ``None`` = all.
        :param exclude_voltage_level_id_regex: Filter: drop the voltage levels whose id matches this regular
            expression, e.g. an operator's naming convention for equivalent nodes. ``None`` = none.
        :param exclude_branches_near_fictitious_injection: Keep out of the score, but still report (the
            ``*_excluded`` tables), a REAL branch whose end voltage level carries a large fictitious
            injection: the current it carries was invented by a network reduction.
        :param fictitious_p0_threshold: MW of fictitious injection above which a voltage level counts.
        :param fictitious_q0_threshold: MVar, likewise (either one is enough).

        The filters (:func:`~.selection.select_monitored_elements`) only narrow what ``None`` means; an
        explicit list or table is taken as given. They are fixed once the loss is tied to a network, so
        they live in :attr:`selection`, apart from the weights a run may still change.

        Anything but tables makes a loss that is not tied to a network yet: :meth:`bound` resolves
        ``None`` and id lists on a network, which :meth:`TensioProblem.create
        <tensio.problem.TensioProblem.create>` does.
        """
        self.lines_to_optimize = lines_to_optimize
        self.twt_to_optimize = twt_to_optimize
        self.bus_to_optimize = bus_to_optimize
        self.lines_excluded = _empty_like(lines_to_optimize) if lines_excluded is None else lines_excluded
        self.twt_excluded = _empty_like(twt_to_optimize) if twt_excluded is None else twt_excluded
        self.epsilon_i = epsilon_i
        self.epsilon_v = epsilon_v
        self.lambda_i = lambda_i
        self.lambda_v = lambda_v
        self.lambda_j = lambda_j
        #: The filters of the selections left to ``None``, read once by :meth:`bound`.
        self.selection = {
            "min_nominal_v": min_nominal_v, "countries": countries,
            "exclude_voltage_level_id_regex": exclude_voltage_level_id_regex,
            "exclude_branches_near_fictitious_injection": exclude_branches_near_fictitious_injection,
            "fictitious_p0_threshold": fictitious_p0_threshold, "fictitious_q0_threshold": fictitious_q0_threshold,
        }

    @classmethod
    def build(cls, network: pn.Network, cfg: Mapping) -> Loss:
        """The config form: a loss made of the keyword arguments in *cfg* (selection filters and weights),
        tied to *network*."""
        return cls(**cfg).bound(network)

    def take_weights(self, other: "Loss") -> None:
        """Take the weights (:attr:`WEIGHTS`) of *other*, all of them, and keep this loss's own selection."""
        for name in self.WEIGHTS:
            setattr(self, name, getattr(other, name))

    def bound(self, network: pn.Network) -> "Loss":
        """A copy of this loss tied to *network*: every ``None`` selection becomes all the network's
        elements of that kind (those its filters keep), every id list the table of those elements. Tables pass through, and this
        loss is left as it is, so one can be bound to several networks.

        :raises KeyError: If a listed id is not a connected, non-fictitious element of *network*.
        """
        names = ("lines_to_optimize", "twt_to_optimize", "bus_to_optimize")
        given = {name: getattr(self, name) for name in names}
        bound = copy.copy(self)
        if any(value is None for value in given.values()):
            default = select_monitored_elements(network, **getattr(self, "selection", {}))
            defaults = dict(zip(names, (default.lines, default.twt, default.buses)))
        if any(value is not None and not isinstance(value, pd.DataFrame) for value in given.values()):
            # What an explicit id may name: everything, the branches the default selection splits off included.
            every = select_monitored_elements(network, exclude_branches_near_fictitious_injection=False)
            everything = dict(zip(names, (every.lines, every.twt, every.buses)))
        for name, value in given.items():
            if value is None:
                table = defaults[name]
            elif isinstance(value, pd.DataFrame):
                table = value
            else:
                ids = [value] if isinstance(value, str) else list(value)
                unknown = [i for i in ids if i not in everything[name].index]
                if unknown:
                    raise KeyError(f"{name}: {unknown} not among the connected, non-fictitious elements of the network")
                table = everything[name].loc[ids]
            setattr(bound, name, table)
        for name, kept, split_off in (("lines_excluded", "lines_to_optimize", "lines_excluded"),
                                      ("twt_excluded", "twt_to_optimize", "twt_excluded")):
            if getattr(self, name) is None:
                setattr(bound, name, getattr(default, split_off) if given[kept] is None
                        else getattr(bound, kept).iloc[:0])
        return bound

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
            "bus_voltage_score": float(voltage_term(v, *self.voltage_limits(), self.epsilon_v, xp=np)),
            "line_joule_score": float(joule_term(lines.p1.to_numpy(), lines.p2.to_numpy(), xp=np)),
            "twt_joule_score": float(joule_term(twt.p1.to_numpy(), twt.p2.to_numpy(), xp=np)),
        }
        score = (
            self.lambda_i * (terms["line_overflow_score"] + terms["twt_overflow_score"])
            + self.lambda_v * terms["bus_voltage_score"]
            + self.lambda_j * (terms["line_joule_score"] + terms["twt_joule_score"])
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
        if not isinstance(self.bus_to_optimize, pd.DataFrame):
            raise RuntimeError("This Loss is not tied to a network yet: use loss.bound(network), "
                               "or pass it to TensioProblem.create(network, loss=...)")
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
                                  self.epsilon_i, xp=np))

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
        return dict(v_min=v_min, v_max=v_max, lim1=lim1, lim2=lim2,
                    epsilon_v=self.epsilon_v, epsilon_i=self.epsilon_i,
                    lambda_v=self.lambda_v, lambda_i=self.lambda_i, lambda_j=self.lambda_j)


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

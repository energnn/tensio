# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import logging

import numpy as np
import pandas as pd
import pypowsybl.network as pn
from omegaconf import DictConfig

from ..simulation import run_simulation
from .loss import current_term, joule_term, voltage_term
from .selection import SELECTION_KEYS, select_monitored_elements
from .violations import monitoring_metrics

logger = logging.getLogger("tensio")

#: The score's terms, in ``infos["compute_score"]``: score = λ_i·(the two overflows) + λ_v·voltage + λ_j·(the two Joules).
SCORE_TERMS = ("line_overflow_score", "twt_overflow_score", "bus_voltage_score", "line_joule_score", "twt_joule_score")


class ObjectiveFunction:
    """The objective after an AC load flow, over the monitored elements: lines, 2WTs and buses of the
    optimised voltage levels.

    ``score = λ_i·(line + twt current overload) + λ_v·bus voltage dead-band + λ_j·(line + twt Joule losses)``,
    the terms defined once in :mod:`tensio.process.objective.loss` (shared with the gradient). Lower is better. With
    ``get_info=True`` it also returns the per-term breakdown and the monitoring metrics (violation counts,
    extreme values, total losses: :func:`~tensio.process.objective.violations.monitoring_metrics`) of the same load flow.
    """

    def __init__(
        self,
        lines_to_optimize: pd.DataFrame,
        twt_to_optimize: pd.DataFrame,
        bus_to_optimize: pd.DataFrame,
        epsilon_i: float = 0.05,
        epsilon_v: float = 0.05,
        lambda_i: float = 1.0,
        lambda_v: float = 1.0,
        lambda_j: float = 1.0,
        lines_excluded: pd.DataFrame | None = None,
        twt_excluded: pd.DataFrame | None = None,
    ):
        self.lines_to_optimize = lines_to_optimize
        self.twt_to_optimize = twt_to_optimize
        self.bus_to_optimize = bus_to_optimize
        # Monitored but NOT optimised: reported by tensio.process.objective.violations, and absent from
        # every score term and from the sensitivity factor matrix. Default empty = nothing excluded.
        _empty = lines_to_optimize.iloc[:0]
        self.lines_excluded = _empty if lines_excluded is None else lines_excluded
        self.twt_excluded = twt_to_optimize.iloc[:0] if twt_excluded is None else twt_excluded
        self.epsilon_i = epsilon_i
        self.epsilon_v = epsilon_v
        self.lambda_i = lambda_i
        self.lambda_v = lambda_v
        self.lambda_j = lambda_j

    @classmethod
    def build(cls, network: pn.Network, cfg: DictConfig) -> "ObjectiveFunction":
        """Build from a network (to identify monitored elements) and a config.

        ``cfg.min_nominal_v`` (kV, default 200) sets the minimum nominal voltage a voltage level must
        exceed to be optimised; it selects the monitored elements and is not an ObjectiveFunction field,
        so it is popped out before the remaining weights/deadbands are forwarded to ``__init__``.

        ``cfg.countries`` and ``cfg.exclude_voltage_level_id_regex`` (default None = no filter) are the
        operator-specific selection filters, e.g. ``[FR]`` and ``"^[.Z0-9]"``; ``countries``
        is also the home area of the optional border reduction.

        ``cfg.exclude_branches_near_fictitious_injection`` (default True) likewise only steers the
        selection. Note what it is NOT: the branch itself is a real one (a *fictitious* branch is already
        dropped, separately, by the ``~fictitious`` filter). This keeps out a REAL branch whose end
        voltage level carries a large fictitious INJECTION — above ``cfg.fictitious_p0_threshold`` MW or
        ``cfg.fictitious_q0_threshold`` MVar — because the current such a branch carries was invented by
        the border reduction. Those branches stay reported, flagged ``excluded``.

        Every selection-only key MUST be in :data:`~.selection.SELECTION_KEYS`: whatever remains is forwarded
        to ``__init__`` as a keyword, so a selection-only key left in would raise TypeError.
        """
        params = {**cfg}  # plain-dict copy of the (Dict)Config so we can pop the selection-only keys
        selection = {key: params.pop(key) for key in SELECTION_KEYS if key in params}
        monitored = select_monitored_elements(network, **selection)
        return cls(
            lines_to_optimize=monitored.lines, twt_to_optimize=monitored.twt, bus_to_optimize=monitored.buses,
            lines_excluded=monitored.lines_excluded, twt_excluded=monitored.twt_excluded, **params
        )

    def __call__(
        self,
        network: pn.Network,
        get_info: bool = False,
        precomputed_converged: bool | None = None,
        report_node=None
    ) -> tuple[float, dict]:
        """Run an AC load-flow and evaluate the objective on *network*.

        Args:
            network:               Network to evaluate (mutated in-place by the load-flow).
            get_info:              If True, return a populated info dict; otherwise return ``{}``.
            precomputed_converged: If not None, skip the load-flow entirely and use this
                                   convergence flag (caller has already run an LF, e.g.
                                   via the async path, and set the working variant).
            report_node: Optional pypowsybl ``ReportNode`` to capture the load-flow's OLF
                trace (outer-loop / Newton-Raphson messages), e.g. to diagnose divergence.

        Returns:
            ``(score, infos)`` where ``infos`` contains (when ``get_info=True``):
            ``converged``, ``score``, per-term scores, and ``"other"`` with
            raw physical monitoring metrics. The score is NaN when the load flow did not converge.
        """
        # 1. Run an AC simulation (unless caller already did and passed the result).
        if precomputed_converged is None:
            converged = run_simulation(network, report_node=report_node)
        else:
            converged = precomputed_converged

        # 2. The loss terms over the monitored outputs (tensio.process.objective.loss, the gradient's own definition).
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
        if not converged:
            score = float("nan")  # the terms skip NaN readings, so a diverged state would sum to a good score

        if get_info:
            infos = {
                "converged": converged,
                **terms,
                "score": score,
                "other": monitoring_metrics(self, v, lines, twt),
            }
        else:
            # Always surface convergence (a cheap bool) even on the light path, so
            # callers (e.g. the descent loop) can detect and reject a step whose
            # load-flow diverged, which scores NaN.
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
                                  self.epsilon_i, xp=np))

    def monitored_outputs(self, network: pn.Network) -> tuple[np.ndarray, ...]:
        """``(v, i1, i2, p1, p2)`` at the solved state, branches as lines then 2WTs: the inputs of
        :func:`~tensio.process.objective.loss.tensio_loss`, aligned with :meth:`loss_constants`."""
        v, lines, twt = self.read_outputs(network)
        cat = lambda a: np.concatenate([lines[a].to_numpy(), twt[a].to_numpy()])
        return v, cat("i1"), cat("i2"), cat("p1"), cat("p2")

    def loss_constants(self) -> dict:
        """The keyword arguments :func:`~tensio.process.objective.loss.tensio_loss` needs besides the outputs."""
        v_min, v_max = self.voltage_limits()
        lim = pd.concat([self.lines_to_optimize, self.twt_to_optimize])
        lim1, lim2 = self.current_limits(lim)
        return dict(v_min=v_min, v_max=v_max, lim1=lim1, lim2=lim2,
                    epsilon_v=self.epsilon_v, epsilon_i=self.epsilon_i,
                    lambda_v=self.lambda_v, lambda_i=self.lambda_i, lambda_j=self.lambda_j)

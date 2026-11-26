# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The objective, written once: the score (numpy) and its gradient (``jax.grad``) both use these terms.

Over the *monitored outputs* — bus voltages ``v`` (kV), branch currents ``i1/i2`` (A) and active powers
``p1/p2`` (MW), lines then 2WTs — with ``xp`` the array module, ``numpy`` for the score and ``jax.numpy``
for the gradient. A lower score is better; every term is non-negative and a NaN reading (a diverged load
flow) contributes nothing:

* voltage dead-band ``Σ relu(v_norm-(1-eps_v))² + relu(eps_v-v_norm)²``, ``v_norm = (v-v_min)/(v_max-v_min)``
* current overload  ``Σ relu(i1/L1-(1-eps_i))² + relu(i2/L2-(1-eps_i))²``, ``L`` the permanent limits
* Joule losses      ``Σ |p1 + p2|`` (MW), weighted small: it only separates equally compliant states

The reverse-mode seeds ``dL/dy`` are the cotangents pypowsybl ``run_adjoint`` contracts into
``d(score)/d(lever)`` (:mod:`tensio.process.gradient.adjoint`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def voltage_term(v, v_min, v_max, epsilon_v, xp=jnp):
    """Voltage dead-band term: squared excursion of ``v_norm`` outside ``[epsilon_v, 1 - epsilon_v]``."""
    v_norm = (v - v_min) / (v_max - v_min)
    return xp.nansum(xp.maximum(v_norm - (1.0 - epsilon_v), 0.0) ** 2 + xp.maximum(epsilon_v - v_norm, 0.0) ** 2)


def current_term(i1, i2, lim1, lim2, epsilon_i, xp=jnp):
    """Current overload term: squared excess of ``i/limit`` over ``1 - epsilon_i``, at both branch ends."""
    return xp.nansum(xp.maximum(i1 / lim1 - (1.0 - epsilon_i), 0.0) ** 2
                     + xp.maximum(i2 / lim2 - (1.0 - epsilon_i), 0.0) ** 2)


def joule_term(p1, p2, xp=jnp):
    """Joule losses ``Σ |p1 + p2|`` (MW)."""
    return xp.nansum(xp.abs(p1 + p2))


def tensio_loss(v, i1, i2, p1, p2, *, v_min, v_max, lim1, lim2,
             epsilon_v: float, epsilon_i: float, lambda_v: float, lambda_i: float, lambda_j: float):
    """Scalar objective over the monitored outputs (``ObjectiveFunction.monitored_outputs`` order)."""
    return (lambda_v * voltage_term(v, v_min, v_max, epsilon_v)
            + lambda_i * current_term(i1, i2, lim1, lim2, epsilon_i)
            + lambda_j * joule_term(p1, p2))


def loss_cotangents(v, i1, i2, p1, p2, **kwargs):
    """``dL/d(v, i1, i2, p1, p2)``, the reverse-mode seeds for ``run_adjoint``. NaNs (diverged readings,
    NaN padding) are zeroed."""
    grads = jax.grad(tensio_loss, argnums=(0, 1, 2, 3, 4))(v, i1, i2, p1, p2, **kwargs)
    return tuple(jnp.nan_to_num(g) for g in grads)

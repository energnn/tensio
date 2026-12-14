# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Decision-space wrapping (pure JAX): the relaxation that sits on top of the physics so
``jax.grad`` turns a family's ``theta_bar = d(loss)/d(physical variable)`` into its ``d(score)/ddelta``.
The binary families relax their on/off switch with a sigmoid (straight-through) of their logit, held within
its bound; the continuous ones (secondary voltage control zones, generator voltage setpoints) are linear. A family describes its own with ``relaxation(network)``."""
import jax
import jax.numpy as jnp
import numpy as np

from ..jit_padding import as_scalar, pad1d, target_len


# --- The relaxation wrap as MODULE-LEVEL, arrays-only functions. ----------------------------------
# theta = d(loss)/d(p_phys) comes in already-contracted from run_adjoint (eager, out of jax); these only
# wrap it into delta space. Every input is a traced arg — nothing closes over the network or per-step data —
# so the trace is stable across steps (no host-RAM leak) and it is jittable as-is. jax.grad of the
# surrogate reproduces the STE sigmoid derivative exactly, so no hand-derivation.
def _binary_surrogate(delta, theta, z0, factor, scale, beta, max_logit):
    z = z0 + delta * factor
    # The logit is held within ±max_logit, straight-through: the slope is the sigmoid's AT the bound for a
    # decision beyond it, not the vanishing one further out, so such a lever still gets its way back.
    z = z + jax.lax.stop_gradient(jnp.clip(z, -max_logit, max_logit) - z)
    return beta * jnp.sum(jax.lax.stop_gradient(theta) * scale * jax.nn.sigmoid(z))


def _linear_surrogate(delta, theta, z0, factor, beta):
    return beta * jnp.sum(jax.lax.stop_gradient(theta) * (z0 + delta * factor))


# jit so each compiles once per (shape, dtype) and is reused, rather than being re-traced+re-compiled
# each step. All inputs are traced args (nothing baked or closed over), which keeps the cache key stable
# across steps. NOTE: callers must feed DATASET-MAX-padded lengths (see jit_padding.target_len / decision_gradient);
# a Ray actor in training solves a different-sized network each step, so the raw lengths would compile+
# cache a fresh XLA executable per size (unbounded, since jax.jit never evicts) — padding to the dataset
# max compiles once. (That, plus the split keeping the network out of the closure, is what stops the
# host-RAM growth; un-jitted jax.grad in a loop also retains per-call artifacts.)
binary_grad_delta = jax.jit(jax.grad(_binary_surrogate, argnums=0))  # d(score)/ddelta, binary lever family
linear_grad_delta = jax.jit(jax.grad(_linear_surrogate, argnums=0))  # ... continuous families


def decision_space_gradient(spec: dict, delta: np.ndarray, theta: np.ndarray, pad_len: int | None) -> np.ndarray:
    """``d(score)/ddelta`` for one family from its ``theta_bar = d(loss)/d(p_phys)``: the relaxation
    chain rule (*spec*: the family's ``relaxation``) via the jitted surrogate grads, padded to *pad_len*
    (dataset max) and sliced back."""
    delta = np.asarray(delta, dtype=float)
    n_lev = delta.shape[0]
    nl = target_len(n_lev, pad_len)
    delta_p, theta_p, z0_p = pad1d(delta, nl, 0.0), pad1d(theta, nl, 0.0), pad1d(spec["z0"], nl, 0.0)
    if spec["binary"]:
        g = binary_grad_delta(delta_p, theta_p, z0_p, as_scalar(spec["factor"]), pad1d(spec["scale"], nl, 0.0),
                               as_scalar(spec["beta"]), pad1d(spec["max_logit"], nl, 0.0))
    else:
        if spec["scale"] is not None:  # the share of theta each lever gets (generators regulating one bus)
            theta_p = pad1d(np.asarray(theta, dtype=float) * spec["scale"], nl, 0.0)
        g = linear_grad_delta(delta_p, theta_p, z0_p, as_scalar(spec["factor"]), as_scalar(spec["beta"]))
    return np.asarray(g)[:n_lev]

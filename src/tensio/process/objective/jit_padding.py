# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Shape stabilisation for the gradient's jits (the loss cotangents of :mod:`tensio.process.objective.loss` and the lever relaxations of
:mod:`tensio.process.objective.levers.relaxation`).

jax.jit caches ONE XLA executable per distinct input SHAPE and never evicts. A Ray actor in TRAINING
solves a different network every step (different #buses / #branches / #levers), so calling the jits with
the raw per-network lengths recompiles at every new size and the XLA cache grows without bound (a
host-RAM leak that only shows up on the training loader, not a single-problem descent). The loader pads
every call to the DATASET-wide monitored max (process.jit_pad_shapes) so the jits compile ONCE for the
whole run — the same idea as energnn padding every batch to the dataset max_shape so its nnx.jit model
compiles once. Padding is masking-safe for free: the loss uses nansum and loss_cotangents nan_to_num, so
NaN-padded readings add 0 loss and 0 cotangent; the surrogate grads are 0-padded (theta/scale/z0/delta =
0 -> 0 gradient at those slots). Every output is sliced back to the real length -> numerically identical.

The cache key is also the TYPE of each scalar arg, not only the array shapes: a Python float, a Python
int, an np.float64 and a jax scalar each key their own executable even when equal (a `beta: 1` in the
YAML, or a constant read out of a DataFrame, would compile again). Every scalar is therefore passed
through as_scalar, and every array through pad1d (always float64 numpy), so only the shapes vary.
"""
import logging

import numpy as np

logger = logging.getLogger("tensio")


def pad1d(arr, n: int, fill: float) -> np.ndarray:
    """Pad a 1-D array up to length *n* with *fill* (no-op when already >= n)."""
    a = np.asarray(arr, dtype=float)
    return a if a.shape[0] >= n else np.concatenate([a, np.full(n - a.shape[0], fill)])


def as_scalar(x) -> float:
    """A scalar jit arg as a plain Python float, so its type never changes the jit cache key."""
    return float(x)


def target_len(actual: int, pad: int | None) -> int:
    """The length to compile the jits at: the DATASET-wide max the process carries (``process.jit_pad_shapes``,
    from the feature-store dataset metadata, set by the training loader) -> one compilation for the whole run.
    Without it (a single problem: run_descent, tests) the instance's own length. Never below *actual*, which
    would truncate real readings: an instance above the dataset max keeps its length, and compiles again."""
    if pad is None:
        return actual
    if pad < actual:
        logger.warning("vjp jit padding: length %d exceeds the dataset max %d (extra compilation). Is this "
                       "instance from another dataset?", actual, pad)
        return actual
    return pad

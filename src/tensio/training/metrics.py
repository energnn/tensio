# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""The batch metrics the trainer logs: per-member metric dicts merged into numeric lists, statistics of a
series, and gradient norms (the lever metrics are in :mod:`.lever_metrics`). Plain numpy on the members'
values, nothing Ray-specific."""
import copy
import logging

import flatdict
import numpy as np
from energnn.graph import Graph, separate_graphs

logger = logging.getLogger("tensio")


def numeric_metrics(metrics: dict) -> dict:
    """Keep only metric leaves coercible to a float array.

    The trainer's tracker calls ``np.isnan`` / ``np.nanmean`` on every flattened leaf, so a non-numeric
    leaf crashes the whole run at a log step (``TypeError: ufunc 'isnan' not supported``). The prime
    offender is a retreated gradient, which records its caught exception as an ``error`` MESSAGE string
    (see ``TensioProcess.get_gradient``): useful in logs, poison in the numeric metric stream. Drop such
    leaves (logging them so the reason survives); numeric leaves — including the ``retreat`` flag — stay.
    """
    clean = {}
    for key, values in metrics.items():
        try:
            np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            logger.warning("batch metrics: dropping non-numeric metric '%s' = %r", key, values)
            continue
        clean[key] = values
    return clean


_STATISTICS = {
    "rmse": lambda a: np.sqrt(np.nanmean(a**2)),
    "mae": lambda a: np.nanmean(np.abs(a)),
    "mean": np.nanmean,
    "std": np.nanstd,
    "max": np.nanmax,
    **{f"{q}th": (lambda a, q=q: np.nanpercentile(a, q=q)) for q in (90, 75, 50, 25, 10)},
    "min": np.nanmin,
}


def series_statistics(values: list[float] | np.ndarray) -> dict[str, float]:
    """Summary statistics for one batch-level numeric series (all NaN when it has no value)."""
    array = np.asarray(values, dtype=float)
    empty = array.size == 0 or np.all(np.isnan(array))
    return {key: float("nan") if empty else float(stat(array)) for key, stat in _STATISTICS.items()}


def _series_mean(values: list[float] | np.ndarray) -> float:
    """NaN-safe mean for a batch metric without calculating its full distribution."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmean(array))


def merge_member_metrics(metrics_list: list[dict]) -> dict:
    """The members' metric dicts as one ``{"a/b/c": [value per member]}`` dict, numeric leaves only."""
    metrics_list = [flatdict.FlatDict(metrics, delimiter="/") for metrics in metrics_list]
    all_keys = set.union(*[set(metrics.keys()) for metrics in metrics_list]) if metrics_list else set()
    return numeric_metrics({k: [m.get(k, np.nan) for m in metrics_list] for k in all_keys})


def gradient_norm_metrics(gradient: Graph) -> dict:
    """Mean per-case gradient norms, globally and per lever family.

    The batch gradient is a padded collation of heterogeneous cases. For monitoring, retain one
    representative scalar per norm rather than computing the full cross-case distribution at every
    training step.
    """
    gradient_list = separate_graphs(gradient) if gradient.is_batch else [copy.deepcopy(gradient)]
    family_l2: dict[str, list[float]] = {key: [] for key in gradient.hyper_edge_sets}
    total_l2 = []
    total_linf = []

    for member_gradient in gradient_list:
        member_gradient.unpad()
        member_sq = 0.0
        member_linf = 0.0
        member_has_nan = False
        for key, hes in member_gradient.hyper_edge_sets.items():
            if hes.feature_array is None:
                family_l2[key].append(0.0)
                continue
            values = np.asarray(hes.feature_array, dtype=float).reshape(-1)
            if values.size == 0:
                family_l2[key].append(0.0)
                continue
            if np.any(np.isnan(values)):
                family_l2[key].append(float("nan"))
                member_has_nan = True
                continue
            family_sq = float(np.dot(values, values))
            family_l2[key].append(family_sq ** 0.5)
            member_sq += family_sq
            member_linf = max(member_linf, float(np.max(np.abs(values))))
        total_l2.append(float("nan") if member_has_nan else member_sq ** 0.5)
        total_linf.append(float("nan") if member_has_nan else member_linf)

    metrics = {
        "norm_l2": _series_mean(total_l2),
        "norm_linf": _series_mean(total_linf),
    }
    for family_key, values in family_l2.items():
        metrics[f"by_family/{family_key}/norm_l2"] = _series_mean(values)
    return metrics

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""One problem's lever metrics: the statistics of each family's lever features over its levers (the continuous
families' per nominal voltage too) and the binary families' switching counts. Plain numpy on the values the
families report (``metric_values``)."""
import numpy as np

from .levers import FAMILIES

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
    """Summary statistics of one numeric series (all NaN when it has no value)."""
    array = np.asarray(values, dtype=float)
    empty = array.size == 0 or np.all(np.isnan(array))
    return {key: float("nan") if empty else float(stat(array)) for key, stat in _STATISTICS.items()}


def _nominal_voltage_metric_label(nominal_v: float) -> str:
    return f"{nominal_v:g}kv".replace(".", "p")


def _family_metric_features(family_values: dict) -> dict[str, np.ndarray]:
    """Return metric features for one lever family."""
    if "features" in family_values:
        return {key: np.asarray(value, dtype=float) for key, value in family_values["features"].items()}
    return {family_values["feature"]: np.asarray(family_values["value"], dtype=float)}


#: Per-member switching counts of a binary family, which the batch reduces to statistics across members.
SWITCH_COUNTS = ("n_active", "n_available", "active_ratio", "n_activated", "n_deactivated", "n_changed")


def _member_feature_statistics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return series_statistics(values if values.size else np.asarray([0.0], dtype=float))


def _switch_counts(logit: np.ndarray, baseline_active: np.ndarray) -> dict[str, float]:
    active, baseline = np.asarray(logit, dtype=float) > 0.0, np.asarray(baseline_active, dtype=bool)
    n_active, n_available = float(np.sum(active)), float(len(active))
    return {"n_active": n_active, "n_available": n_available,
            "active_ratio": n_active / n_available if n_available > 0 else 0.0,
            "n_activated": float(np.sum(active & ~baseline)), "n_deactivated": float(np.sum(~active & baseline)),
            "n_changed": float(np.sum(active != baseline))}


def member_lever_metrics(values: dict) -> dict:
    """One member's lever metrics from its lever values (:meth:`Levers.metric_values <.levers.Levers.metric_values>`), nested so the
    batch flattens them to ``<family key>/<feature>/<stat>``: each feature's statistics over the member's
    levers, the continuous families' per nominal voltage too, and the raw switching counts of the binary families
    (the batch turns them into statistics across its members:
    :func:`tensio.training.lever_metrics.aggregate_switching_counts`)."""
    metrics: dict = {}
    for family in FAMILIES:
        family_values = values.get(family.key)
        features = (_family_metric_features(family_values) if family_values is not None
                    else {feature: np.asarray([], dtype=float) for feature in family.metric_features})
        metrics[family.key] = {feature: _member_feature_statistics(value) for feature, value in features.items()}
        if family.binary:
            metrics[family.key].update(
                _switch_counts(features["logit"], family_values["baseline_active"]) if family_values is not None
                else dict.fromkeys(SWITCH_COUNTS, 0.0))

    for family in FAMILIES:  # the continuous families, per nominal voltage
        family_values = values.get(family.key)
        if family_values is None or "nominal_v" not in family_values:
            continue
        features = _family_metric_features(family_values)
        nominal_v = np.asarray(family_values["nominal_v"], dtype=float)
        for label_value in np.unique(nominal_v[np.isfinite(nominal_v)]):
            mask = nominal_v == label_value
            metrics[family.key][f"nominal_v_{_nominal_voltage_metric_label(label_value)}"] = {
                feature: _member_feature_statistics(value[mask]) for feature, value in features.items()}
    return metrics

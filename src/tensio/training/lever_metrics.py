# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The lever metrics: per member, the statistics of each family's lever features (the secondary voltage control zones' per pilot
nominal voltage too) and the binary families' switching counts; across the batch, the statistics of those
counts."""
import numpy as np

from ..process import FAMILIES, ControllableSecondaryVoltageControlZones
from .metrics import series_statistics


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
    """One member's lever metrics from its lever values (``TensioProcess.lever_metric_values``), nested so the
    batch flattens them to ``<family key>/<feature>/<stat>``: each feature's statistics over the member's
    levers, the secondary voltage control zones' per pilot nominal voltage too, and the raw switching counts of the binary families
    (see :func:`aggregate_switching_counts`)."""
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

    secondary_voltage_control_values = values.get(ControllableSecondaryVoltageControlZones.key)
    if secondary_voltage_control_values is not None and "nominal_v" in secondary_voltage_control_values:
        features = _family_metric_features(secondary_voltage_control_values)
        nominal_v = np.asarray(secondary_voltage_control_values["nominal_v"], dtype=float)
        for label_value in np.unique(nominal_v[np.isfinite(nominal_v)]):
            mask = nominal_v == label_value
            metrics[ControllableSecondaryVoltageControlZones.key][f"nominal_v_{_nominal_voltage_metric_label(label_value)}"] = {
                feature: _member_feature_statistics(value[mask]) for feature, value in features.items()}
    return metrics


def aggregate_switching_counts(metrics: dict) -> dict:
    """Replace each binary family's per-member switching counts (``levers/<key>/<count>``, one value per
    member) with their statistics across the members (``levers/<key>/<count>/<stat>``), in place."""
    for family in FAMILIES:
        if not family.binary:
            continue
        for count in SWITCH_COUNTS:
            key = f"levers/{family.key}/{count}"
            if key in metrics:
                for stat, value in series_statistics(metrics.pop(key)).items():
                    metrics[f"{key}/{stat}"] = value
    return metrics

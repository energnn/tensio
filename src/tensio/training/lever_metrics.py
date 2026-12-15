# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The lever metrics across a batch: the statistics of the binary families' switching counts over its members
(each member's own lever metrics: :func:`tensio.process.objective.levers.metrics.member_lever_metrics`)."""
from ..process import FAMILIES
from ..process.objective.levers.metrics import SWITCH_COUNTS, series_statistics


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

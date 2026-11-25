# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""What a solved state violates: the monitoring metrics of the objective's monitored elements (violation counts,
extreme values, total losses) and their violation count. None of it is part of the score or its gradient; it
reads the objective's monitored selection and limits, no load flow."""
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pypowsybl.network as pn

from .loss import joule_term

if TYPE_CHECKING:
    from .function import ObjectiveFunction


def _nanmax0(a) -> float:
    """``np.nanmax`` as a float, but 0.0 when there is no non-NaN value instead of raising / returning NaN.

    A monitored family can be empty (e.g. a network with no two-winding transformers to optimise),
    and ``np.nanmax([])`` raises "zero-size array to reduction operation fmax which has no identity".
    It can also be all NaN: a branch without a permanent current limit has a NaN loading, and when every
    monitored branch of the family lacks one ``np.nanmax`` returns NaN. Either way there is no overflow /
    over-range to report, so 0.0 is the right metric.
    """
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return float(a.max()) if a.size else 0.0



def monitoring_metrics(obj: "ObjectiveFunction", v: np.ndarray, lines: pd.DataFrame, twt: pd.DataFrame) -> dict:
    """Raw physical metrics of a solved state (see :meth:`~tensio.process.objective.function.ObjectiveFunction.read_outputs`)."""
    def overloads(branches: pd.DataFrame, table: pd.DataFrame) -> tuple[int, float]:
        lim1, lim2 = obj.current_limits(table)
        i1_pu, i2_pu = branches.i1.to_numpy() / lim1, branches.i2.to_numpy() / lim2
        return (int(np.nansum((i1_pu > 1.0) | (i2_pu > 1.0))),
                float(max(_nanmax0(np.maximum(i1_pu, i2_pu)) - 1.0, 0.0)))

    n_line, max_line = overloads(lines, obj.lines_to_optimize)
    n_twt, max_twt = overloads(twt, obj.twt_to_optimize)
    v_min, v_max = obj.voltage_limits()
    return {
        "n_line_violations": n_line,
        "max_line_overflow_pu": max_line,
        "n_twt_violations": n_twt,
        "max_twt_overflow_pu": max_twt,
        "n_bus_v_high": int(np.nansum(v > v_max)),
        "n_bus_v_low": int(np.nansum(v < v_min)),
        "max_v_overrange_kv": _nanmax0(np.maximum(v - v_max, 0.0)),
        "max_v_underrange_kv": _nanmax0(np.maximum(v_min - v, 0.0)),
        "total_losses_mw": float(joule_term(lines.p1.to_numpy(), lines.p2.to_numpy(), xp=np)
                                 + joule_term(twt.p1.to_numpy(), twt.p2.to_numpy(), xp=np)),
    }


def count_violations(obj: "ObjectiveFunction", network: pn.Network) -> int:
    """Monitored elements in violation at the solved state (no load flow): line and 2WT overloads
    (either side) plus bus over/under-voltages."""
    m = monitoring_metrics(obj, *obj.read_outputs(network))
    return m["n_line_violations"] + m["n_twt_violations"] + m["n_bus_v_high"] + m["n_bus_v_low"]

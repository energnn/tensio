# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The batch's lever metrics, pinned: every ``levers/...`` key and value the trainer logs.

A heterogeneous batch (the three IEEE-118 variants: different shunt and line counts, so padding is
exercised) at a fixed decision that switches some levers on and off and moves the secondary voltage control targets. Lever
metrics depend only on the decision and the family parameters, not on the load flow, so the reference
(``data/lever_metrics_reference.json``) is deterministic. It pins the per-member feature statistics, the
secondary voltage control statistics per pilot nominal voltage, and the cross-member statistics of the switching counts, from
both ``get_score`` and ``get_gradient``, so a refactor of where they are computed must keep them identical.

Regenerate (only on a deliberate metrics change): ``UPDATE_LEVER_METRICS_REFERENCE=1 pytest`` this file.
"""
import copy
import json
import math
import os

import numpy as np
import pytest
import ray

from tensio.training.actor import TensioProblemRay
from tensio.training.batch import TensioProblemBatch
from tensio.training.sources import FileSource

_REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lever_metrics_reference.json")
_UPDATE = os.environ.get("UPDATE_LEVER_METRICS_REFERENCE") == "1"


@pytest.fixture(scope="module")
def batch(ieee118_variant_data):
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, num_cpus=len(ieee118_variant_data) + 1)
    envs = [TensioProblemRay.remote() for _ in ieee118_variant_data]
    try:
        yield TensioProblemBatch.create(envs, [FileSource(*data) for data in ieee118_variant_data])
    finally:
        for env in envs:
            ray.kill(env)


def _decision(batch):
    """The zero decision moved by a fixed pattern: large enough to switch levers both ways."""
    decision = copy.deepcopy(batch.get_zero_decision()[0])
    rng = np.random.default_rng(0)
    for hes in decision.hyper_edge_sets.values():
        hes.feature_array = 3.0 * rng.normal(size=np.asarray(hes.feature_array).shape)
    return decision


def _levers(metrics: dict) -> dict:
    """The ``levers/...`` metrics as JSON-friendly values (a float, or one float per member)."""
    out = {}
    for key, value in metrics.items():
        if key.startswith("levers/"):
            array = np.asarray(value, dtype=float)
            out[key] = array.tolist() if array.ndim else float(array)
    return out


def _metrics(batch) -> dict:
    decision = _decision(batch)
    _, score_metrics = batch.get_score(decision=decision, step_with_metrics=True)
    _, gradient_metrics = batch.get_gradient(decision=decision, step_with_metrics=True)
    return {"get_score": _levers(score_metrics), "get_gradient": _levers(gradient_metrics)}


def test_lever_metrics_match_reference(batch):
    actual = _metrics(batch)
    if _UPDATE:
        with open(_REFERENCE, "w") as f:
            json.dump(actual, f, indent=1, sort_keys=True)
        pytest.skip(f"reference written to {_REFERENCE}")
    with open(_REFERENCE) as f:
        expected = json.load(f)

    for call in ("get_score", "get_gradient"):
        assert set(actual[call]) == set(expected[call]), f"{call}: lever metric keys changed"
        for key, want in expected[call].items():
            np.testing.assert_allclose(actual[call][key], want, rtol=1e-12, atol=0, equal_nan=True,
                                       err_msg=f"{call}: {key}")


def test_reference_covers_every_kind_of_lever_metric():
    """The reference must exercise what the refactor moves, or matching it proves little."""
    with open(_REFERENCE) as f:
        keys = json.load(f)["get_score"]
    kinds = {
        "per-member features": "levers/controllable_shunts/logit/mean",
        "secondary voltage control per nominal voltage": next((k for k in keys if "/nominal_v_" in k), None),
        "switching counts across members": "levers/controllable_lines/n_changed/mean",
    }
    for kind, key in kinds.items():
        assert key in keys, f"no {kind} metric"
    changed = [keys[f"levers/{f}/n_changed/max"] for f in ("controllable_shunts", "controllable_lines")]
    assert all(not math.isnan(c) and c > 0 for c in changed), f"the decision must switch levers, got {changed}"

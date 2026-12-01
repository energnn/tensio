# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Heterogeneous batch across two *different* networks — IEEE-118 (the main fixture) and IEEE-300.

The existing ``test_batch.py`` batches variants of one network; this pins that a batch of two networks
of very different size (118 vs 300 buses) collates, pads to the per-family max, scores, and gradients
end-to-end — the small+large mix a real training will see.

IEEE-300 is made load-flow-suitable on the fly (``_ieee300_tensio_network``) by disabling ratio-tap-changer
regulation — the scoring load-flow params set ``transformer_voltage_control_on``,
    which does not converge on IEEE-300's 107 transformers; disabling their tap regulation makes it a
    no-op so the *real* scoring params are kept and the load flow converges.
Its controllable levers (all 14 shunts, 8 high-voltage lines, 3 secondary voltage control zones) live in committed CSVs under
``tests/data/config/ieee300/``.
"""
import os

import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
import ray
from energnn.graph import Graph
from omegaconf import DictConfig

from tensio.training.actor import TensioProblemRay
from tensio.training.batch import TensioProblemBatch
from tensio.training.sources import FileSource

_CFG = DictConfig({
    "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 0.2},
    "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 0.4},
    "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
    "loss": {"min_nominal_v": 200.0, "epsilon_i": 0.05, "epsilon_v": 0.05,
                           "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
})

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_TESTS_DIR)
_DATA = os.path.join(_TESTS_DIR, "data")

_IEEE118 = (os.path.join(_DATA, "networks", "ieee118.xiidm"),
            os.path.join(_DATA, "config", "controllable_lines.csv"),
            os.path.join(_DATA, "config", "controllable_shunts.csv"),
            os.path.join(_DATA, "config", "secondary_voltage_control_zones.csv"))
_IEEE300_CFG_DIR = os.path.join(_DATA, "config", "ieee300")


def _ieee300_tensio_network(path: str) -> str:
    """Write a load-flow-suitable IEEE-300 (tap regulation off) to *path*; return it."""
    n = pn.create_ieee300()
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again
    # (1.17.0 per-unit regression): reading all columns throws on IEEE-300.
    rtc = n.get_ratio_tap_changers(attributes=["regulating"])
    if len(rtc):
        n.update_ratio_tap_changers(pd.DataFrame({"regulating": [False] * len(rtc)}, index=rtc.index))
    n.save(path, format="XIIDM")
    return path


@pytest.fixture(scope="session")
def ray_session():
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, num_cpus=4,
                 runtime_env={"working_dir": _PROJECT_ROOT,
                              "excludes": ["/data/", "/scripts/*/outputs/", "*.whl",
                                           "/.pytest_cache/", "/.ruff_cache/", "/src/*.egg-info/"]})
    yield


@pytest.fixture(scope="module")
def batch(ray_session, tmp_path_factory) -> TensioProblemBatch:
    i300 = _ieee300_tensio_network(str(tmp_path_factory.mktemp("ieee300") / "ieee300_fr.xiidm"))
    members = [
        (*_IEEE118, _CFG),
        (i300, os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
         os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
         os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv"), _CFG),
    ]
    envs = [TensioProblemRay.remote() for _ in range(len(members))]
    return TensioProblemBatch.create(envs, [FileSource(*member) for member in members])


@pytest.fixture(scope="module")
def zero_decision(batch: TensioProblemBatch) -> Graph:
    zd, _ = batch.get_zero_decision()
    return zd


def test_batch_has_two_members(batch):
    assert len(batch.envs) == 2


def test_both_scores_finite_and_ieee300_is_a_real_member(batch, zero_decision):
    scores, _ = batch.get_score(decision=zero_decision)
    assert len(scores) == 2
    assert all(np.isfinite(s) for s in scores)
    # index 1 is IEEE-300; a converged, non-degenerate objective (not a null member like raw IEEE-14).
    assert scores[1] > 0.5


def test_padding_is_the_per_family_max_across_the_two_networks(batch):
    # IEEE-300 drives shunts (14 > 118's 13) and lines (8 > 118's 4); zones tie at 3.
    hes = batch.context.hyper_edge_sets
    assert hes["controllable_shunts"].n_obj == 14
    assert hes["controllable_lines"].n_obj == 8
    assert hes["controllable_secondary_voltage_control_zones"].n_obj == 3
    assert batch.context.is_batch


def test_gradient_is_batched_and_nonzero(batch, zero_decision):
    grad, _ = batch.get_gradient(decision=zero_decision)
    assert isinstance(grad, Graph) and grad.is_batch
    l2 = np.sqrt(sum(float(np.nansum(np.asarray(h.feature_array) ** 2))
                     for h in grad.hyper_edge_sets.values()))
    assert np.isfinite(l2) and l2 > 0.0

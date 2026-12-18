# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The vjp gradient's jits stay compiled: repeated calls add no executable to the jit caches.

jax.jit never evicts, so every new cache key is a compilation AND a permanent host-RAM increase. The keys
are the input shapes and the scalar arg TYPES; these tests pin that neither moves across calls — new
decisions, the dataset-max padding, and config scalars given as int or np.float64 instead of float.
"""
import jax

jax.config.update("jax_enable_x64", True)

import copy
import dataclasses
import os

import numpy as np
import pytest
from omegaconf import DictConfig

from tensio.problem import TensioProblem
from tensio.process.objective import gradient as adjoint
from tensio.process.objective.gradient import decision_gradient, jit_cache_sizes
from tensio.process.objective.jit_padding import target_len
from tests.from_files import problem_from_files

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")
_CFG = DictConfig({
    "levers": {"parameters": {
        "shunts": {"init_factor": 1.0, "delta_factor": 1.0},
        "lines": {"init_factor": 1.0, "delta_factor": 1.0},
        "zones": {"init_factor": 1.0, "delta_factor": 0.01},
    }},
    "loss": {
        "selection": {"min_nominal_v": 200.0},
        "parameters": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    },
})


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    return problem_from_files(network_path=_NETWORK_PATH, lines_path=_LINES_PATH,
                                shunts_path=_SHUNTS_PATH, secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH,
                                cfg=_CFG)


def _random_decision(problem, seed):
    decision, _ = problem.get_zero_decision()
    decision = copy.deepcopy(decision)
    rng = np.random.default_rng(seed)
    for hes in decision.hyper_edge_sets.values():
        hes.feature_array = rng.normal(size=np.asarray(hes.feature_array).shape)
    return decision


def test_target_len_prefers_dataset_max_and_never_truncates():
    assert target_len(100, 300) == 300          # the dataset max: one shape for the whole run
    assert target_len(100, None) == 100         # no max (single-problem callers): the instance's own length
    assert target_len(400, 300) == 400          # instance above the max: its own length, never truncated


@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "dataset-max"])
def test_repeated_calls_do_not_recompile(problem, padded):
    process = problem.process
    if padded:
        obj = process.loss
        process.jit_pad_shapes = {
            "n_bus": len(obj.bus_to_optimize) + 37,
            "n_branch": len(obj.lines_to_optimize) + len(obj.twt_to_optimize) + 53,
            "levers": {k: np.asarray(hes.feature_array).shape[0] + 5
                       for k, hes in problem.get_zero_decision()[0].hyper_edge_sets.items()},
        }
    try:
        decision_gradient(process, _random_decision(problem, 0))  # warm-up: compiles what it needs
        warm = jit_cache_sizes()
        for seed in range(1, 4):
            decision_gradient(process, _random_decision(problem, seed))
        assert jit_cache_sizes() == warm
    finally:
        process.jit_pad_shapes = None


def test_scalar_types_do_not_recompile(problem):
    """A config scalar given as int / np.float64 instead of float keys no new executable."""
    process = problem.process
    shunts, obj = process.controllable_shunts, process.loss
    saved = (shunts.parameters, obj.parameters)
    try:
        decision_gradient(process, _random_decision(problem, 0))
        warm = jit_cache_sizes()
        for beta, lambda_v in [(1, 1), (np.float64(1.0), np.float64(1.0)), (np.float32(2.0), 2)]:
            shunts.parameters = dataclasses.replace(saved[0], beta=beta)
            obj.parameters = dataclasses.replace(saved[1], lambda_v=lambda_v)
            decision_gradient(process, _random_decision(problem, 1))
        assert jit_cache_sizes() == warm
    finally:
        shunts.parameters, obj.parameters = saved


def test_compile_budget_warns_once(problem, caplog, monkeypatch):
    monkeypatch.setattr(adjoint, "_COMPILE_BUDGET", 0)
    monkeypatch.setattr(adjoint, "_budget_warned", False)
    with caplog.at_level("WARNING", logger="tensio"):
        decision_gradient(problem.process, _random_decision(problem, 0))
        decision_gradient(problem.process, _random_decision(problem, 1))
    assert sum("compiled executables" in r.getMessage() for r in caplog.records) == 1

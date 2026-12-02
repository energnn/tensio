# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The gradient (JAX loss + one fused ``run_adjoint`` + JAX relaxation) on IEEE-118.

``data/ieee118_gradient_reference.npz`` holds the gradient of the hand-derived adjoint-fused path this
one replaced (commit a7f22c2), at the zero decision and at an off-zero one; the two agreed to 2e-10
there. The on/off families' part was rewritten when their ``alpha_reg`` prior was removed: the new gradient
is the old reference minus that prior, to 2e-10. It pins the loss, the relaxation and the adjoint wiring: a change to any of them that moves the
gradient fails here, locally and through the Ray batch.
"""
import jax

jax.config.update("jax_enable_x64", True)  # the reference is float64

import copy
import os

import numpy as np
import pytest
import ray
from energnn.graph import separate_graphs
from omegaconf import DictConfig

from tensio.problem import TensioProblem
from tensio.process.objective.gradient import decision_gradient
from tensio.process.objective.simulation import TENSIO_DEFAULT_PARAMETERS, run_simulation
from tensio.training.actor import TensioProblemRay
from tensio.training.batch import TensioProblemBatch
from tensio.training.sources import FileSource

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PATHS = dict(
    network_path=os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm"),
    lines_path=os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv"),
    shunts_path=os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv"),
    secondary_voltage_control_path=os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv"),
)
_CFG = DictConfig({
    "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
    "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
    "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
    "loss": {"min_nominal_v": 200.0, "epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
})
_REFERENCE = np.load(os.path.join(_TESTS_DIR, "data", "ieee118_gradient_reference.npz"))
_FAMILIES = ("controllable_shunts", "controllable_lines", "controllable_secondary_voltage_control_zones")


@pytest.fixture(scope="module")
def problem() -> TensioProblem:
    return TensioProblem.create_from_path(**_PATHS, cfg=_CFG)


def _decision(problem, tag: str):
    """The reference's decision *tag* ("zero" / "off"), rebuilt on this problem's zero decision."""
    decision = copy.deepcopy(problem.get_zero_decision()[0])
    for key in _FAMILIES:
        decision.hyper_edge_sets[key].feature_array = _REFERENCE[f"{tag}/delta/{key}"].reshape(-1, 1)
    return decision


def _assert_matches_reference(gradient, tag: str) -> None:
    for key in _FAMILIES:
        np.testing.assert_allclose(np.asarray(gradient.hyper_edge_sets[key].feature_array)[:, 0],
                                   _REFERENCE[f"{tag}/{key}"], rtol=1e-7, atol=1e-9, err_msg=f"{tag}, {key}")


@pytest.mark.parametrize("tag", ["zero", "off"])
def test_gradient_matches_reference(problem, tag):
    gradient, info = problem.get_gradient(decision=_decision(problem, tag))
    _assert_matches_reference(gradient, tag)
    assert "retreat" not in info["compute_gradient"]


def test_batch_gradient_matches_reference(problem):
    """Same gradient through the Ray actors, collation and padding the trainer uses."""
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, num_cpus=3)
    # Actors are separate processes: the driver's jax_enable_x64 does not reach them.
    opts = {"runtime_env": {"env_vars": {"JAX_ENABLE_X64": "1"}}}
    envs = [TensioProblemRay.options(**opts).remote() for _ in range(2)]
    paths = tuple(_PATHS[k] for k in ("network_path", "lines_path", "shunts_path", "secondary_voltage_control_path"))
    batch = TensioProblemBatch.create(envs, [FileSource(*paths, _CFG)] * 2)
    decision, _ = batch.get_zero_decision()
    gradient, _ = batch.get_gradient(decision=decision)
    for member in separate_graphs(gradient):
        member.unpad()
        _assert_matches_reference(member, "zero")


@pytest.mark.xfail(strict=True, reason=(
    "OLF's sensitivity (forward and adjoint, which agree to 1e-16) ignores the distributed slack for these "
    "variable types, while the load flow redistributes the slack (PROPORTIONAL_TO_GENERATION_P_MAX). On "
    "IEEE-118 the secondary voltage control gradient is 8-18% low and 4 of the 12 switched-on shunts get "
    "d(score)/dB of the wrong sign. With distributed_slack=False both match. Strict: passing means OLF was fixed."))
def test_gradient_matches_finite_difference(problem):
    """d(score)/d(physical lever) vs central differences of the real score (full load flow each)."""
    process = problem.process
    zero = problem.get_zero_decision()[0]
    gradient = decision_gradient(process, zero)

    # Secondary voltage control zones are continuous: difference the score along delta directly
    # (gradient = beta·d(score)/ddelta).
    zones_key, h = "controllable_secondary_voltage_control_zones", 0.1
    fd = []
    for i in range(len(process.controllable_secondary_voltage_control_zones.df)):
        scores = []
        for sign in (1, -1):
            d = copy.deepcopy(zero)
            d.hyper_edge_sets[zones_key].feature_array = np.asarray(d.hyper_edge_sets[zones_key].feature_array).copy()
            d.hyper_edge_sets[zones_key].feature_array[i, 0] += sign * h
            scores.append(process.get_score(decision=d)[0])
        fd.append((scores[0] - scores[1]) / (2 * h))
    beta = process.controllable_secondary_voltage_control_zones.beta
    np.testing.assert_allclose(np.asarray(gradient.hyper_edge_sets[zones_key].feature_array)[:, 0] / beta, fd,
                               rtol=0.05, err_msg="svc")

    # Shunts are binary: compare theta = d(score)/dB (the gradient with the relaxation divided out) with a
    # nudge of b_per_section on the switched-on shunts. OLF's network cache ignores b_per_section, so off.
    shunts = process.controllable_shunts
    z = shunts.activation_logit(zero.hyper_edge_sets["controllable_shunts"])
    sigma = 1.0 / (1.0 + np.exp(-z))
    sections = process.network.get_linear_shunt_compensator_sections(all_attributes=True)
    b = sections["b_per_section"][shunts.df.index].to_numpy()
    g = np.asarray(gradient.hyper_edge_sets["controllable_shunts"].feature_array)[:, 0]
    theta = g / shunts.delta_shunt_factor / (shunts.beta * sigma * (1 - sigma) * b)
    saved = dict(TENSIO_DEFAULT_PARAMETERS.provider_parameters)
    TENSIO_DEFAULT_PARAMETERS.provider_parameters = {**saved, "networkCacheEnabled": "false"}
    try:
        on = [i for i, sid in enumerate(shunts.df.index) if shunts.df["section_count"].iloc[i] == 1]
        fd_b = []
        for i in on:
            sid = shunts.df.index[i]
            b0, eps = b[i], abs(b[i]) * 1e-3
            scores = []
            for sign in (1, -1):
                process.network.update_linear_shunt_compensator_sections(id=sid, b_per_section=b0 + sign * eps)
                run_simulation(process.network)
                scores.append(process.loss(network=process.network, precomputed_converged=True)[0])
            process.network.update_linear_shunt_compensator_sections(id=sid, b_per_section=b0)
            fd_b.append((scores[0] - scores[1]) / (2 * eps))
    finally:
        TENSIO_DEFAULT_PARAMETERS.provider_parameters = saved
        process._solved_key = None
    np.testing.assert_allclose(theta[on], fd_b, rtol=0.1, atol=1e-3, err_msg="shunts")

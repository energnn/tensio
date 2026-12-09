# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Fixtures shared across the test suite: the Ray session, the actors of a test module, the IEEE-118 variants."""

import os

# Propagate src/ to subprocesses (e.g. Ray workers) so they can import tensio.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["PYTHONPATH"] = ":".join(filter(None, [_SRC, os.environ.get("PYTHONPATH", "")]))


import pandas as pd
import pypowsybl.network as pn
import pytest
import ray
from omegaconf import DictConfig

# Anchor test data paths on __file__ so tests work regardless of the CWD
# (PyCharm, plain pytest from a sub-directory, etc.).
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_TESTS_DIR)
_BASE_NETWORK = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_BASE_LINES = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_BASE_SHUNTS = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_BASE_SECONDARY_VOLTAGE_CONTROL = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")
_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "loss": {
            "epsilon_i": 0.05,
            "epsilon_v": 0.05,
            "lambda_i": 1.0,
            "lambda_v": 1.0,
            "lambda_j": 0.01,
        },
    }
)


#: The actors a test module reserves: the largest batch of the tests has two members.
N_ACTORS = 2
#: What Ray reserves for each of them, in GiB: the smallest quarter above what an actor uses, which was
#: measured at 0.66 GiB at most over the whole suite (IEEE-118 and IEEE-300 problems).
ACTOR_MEMORY_GB = 0.75


@pytest.fixture(scope="session")
def ray_session():
    """The local Ray cluster of the test session, with one CPU per actor of a test module."""
    # Pin working_dir to the project root so Ray's uv hook can find pyproject.toml regardless of the cwd pytest
    # was launched from (PyCharm uses tests/ as cwd). Excludes skip huge data/output dirs.
    ray.init(
        num_cpus=N_ACTORS,
        runtime_env={
            "working_dir": _PROJECT_ROOT,
            "excludes": ["/data/", "/scripts/*/outputs/", "*.whl", "/.pytest_cache/", "/.ruff_cache/",
                         "/src/*.egg-info/"],
        },
    )
    yield
    ray.shutdown()


@pytest.fixture(scope="module")
def actor_pool(request, ray_session):
    """The actors of a test module: ``N_ACTORS`` of ``ACTOR_MEMORY_GB``, which host every batch of the module
    and are released at its end, so that the session never holds more than these.

    They hold the last batch made on them: a module that makes several batches uses each one before it makes
    the next. A test that needs environment variables in its actors gives them as the parameter,
    ``pytest.mark.parametrize("actor_pool", [{...}], indirect=True)``.
    """
    from tensio.training.actor import TensioActorPool

    pool = TensioActorPool(memory_per_actor_gb=ACTOR_MEMORY_GB, max_actors=N_ACTORS,
                           env_vars=getattr(request, "param", None))
    yield pool
    for actor in pool.actors:
        ray.kill(actor)


@pytest.fixture(scope="session")
def ieee118_variant_data(tmp_path_factory) -> list[tuple[str, str, str, str, DictConfig]]:
    """Two (network_path, lines_path, shunts_path, secondary_voltage_control_path, cfg) tuples with different sizes.

    - **Variant 0**: base IEEE-118 network, all 13 controllable shunts, 4 controllable lines
      (the base network's MHU set has 5 lines but one is already offline, so ``ControllableLines``
      drops it — a line lever can be switched off but never back on).
    - **Variant 1**: generators target_p scaled by 1.15, 10 controllable shunts (3 removed),
      3 controllable lines (1 MHU row removed).

    Variant 1 has strictly smaller controllable hyper-edge sets than Variant 0, so collating them into a
    batch exercises the shape-normalisation and padding code paths.
    """
    tmp = tmp_path_factory.mktemp("ieee118_variants")
    base_lines = pd.read_csv(_BASE_LINES, sep=";")
    base_shunts = pd.read_csv(_BASE_SHUNTS, sep=";")

    # --- Variant 0: unchanged ---
    net0 = pn.load(_BASE_NETWORK)
    p0 = str(tmp / "net0.xiidm")
    net0.save(p0)

    # --- Variant 1: heavier generation (×1.15), 3 fewer shunts, 1 fewer controllable line ---
    net1 = pn.load(_BASE_NETWORK)
    gens1 = net1.get_generators(attributes=["target_p"])
    net1.update_generators(pd.DataFrame({"target_p": gens1["target_p"] * 1.15}, index=gens1.index))
    p1 = str(tmp / "net1.xiidm")
    net1.save(p1)
    shunts1 = base_shunts.iloc[:-3].copy()
    shunts1_path = str(tmp / "shunts1.csv")
    shunts1.to_csv(shunts1_path, sep=";", index=False)
    lines1 = base_lines.iloc[:-1].copy()
    lines1_path = str(tmp / "lines1.csv")
    lines1.to_csv(lines1_path, sep=";", index=False)

    return [
        (p0, _BASE_LINES, _BASE_SHUNTS, _BASE_SECONDARY_VOLTAGE_CONTROL, _CFG),
        (p1, lines1_path, shunts1_path, _BASE_SECONDARY_VOLTAGE_CONTROL, _CFG),
    ]
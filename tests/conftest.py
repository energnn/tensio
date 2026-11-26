# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Session-scoped fixtures shared across the test suite."""

import os

# Propagate src/ to subprocesses (e.g. Ray workers) so they can import tensio.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [_SRC, os.environ.get("PYTHONPATH", "")]))


import pandas as pd
import pypowsybl.network as pn
import pytest
from omegaconf import DictConfig

# Anchor test data paths on __file__ so tests work regardless of the CWD
# (PyCharm, plain pytest from a sub-directory, etc.).
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_NETWORK = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_BASE_LINES = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_BASE_SHUNTS = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_BASE_SECONDARY_VOLTAGE_CONTROL = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")
_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "objective_function": {
            "epsilon_i": 0.05,
            "epsilon_v": 0.05,
            "lambda_i": 1.0,
            "lambda_v": 1.0,
            "lambda_j": 0.01,
        },
    }
)


@pytest.fixture(scope="session")
def ieee118_variant_data(tmp_path_factory) -> list[tuple[str, str, str, str, DictConfig]]:
    """Three (network_path, lines_path, shunts_path, secondary_voltage_control_path, cfg) tuples with different sizes.

    - **Variant 0**: base IEEE-118 network, all 13 controllable shunts, 4 controllable lines
      (the base ``controllable_lines.csv`` has 5 lines but one is already offline, so ``ControllableLines``
      drops it — a line lever can be switched off but never back on).
    - **Variant 1**: generators target_p scaled by 0.85, 11 controllable shunts (2 removed).
    - **Variant 2**: generators target_p scaled by 1.15, 10 controllable shunts (3 removed),
      3 controllable lines (1 ``controllable_lines.csv`` row removed).

    Variants 1 and 2 have strictly smaller controllable hyper-edge sets than Variant 0, so
    collating them into a batch exercises the shape-normalisation and padding code paths.
    """
    tmp = tmp_path_factory.mktemp("ieee118_variants")
    base_lines = pd.read_csv(_BASE_LINES, sep=";")
    base_shunts = pd.read_csv(_BASE_SHUNTS, sep=";")

    # --- Variant 0: unchanged ---
    net0 = pn.load(_BASE_NETWORK)
    p0 = str(tmp / "net0.xiidm")
    net0.save(p0)

    # --- Variant 1: lighter generation (×0.85), 2 fewer controllable shunts ---
    net1 = pn.load(_BASE_NETWORK)
    gens1 = net1.get_generators(attributes=["target_p"])
    net1.update_generators(pd.DataFrame({"target_p": gens1["target_p"] * 0.85}, index=gens1.index))
    p1 = str(tmp / "net1.xiidm")
    net1.save(p1)
    shunts1 = base_shunts.iloc[:-2].copy()
    shunts1_path = str(tmp / "shunts1.csv")
    shunts1.to_csv(shunts1_path, sep=";", index=False)

    # --- Variant 2: heavier generation (×1.15), 3 fewer shunts, 1 fewer controllable line ---
    net2 = pn.load(_BASE_NETWORK)
    gens2 = net2.get_generators(attributes=["target_p"])
    net2.update_generators(pd.DataFrame({"target_p": gens2["target_p"] * 1.15}, index=gens2.index))
    p2 = str(tmp / "net2.xiidm")
    net2.save(p2)
    shunts2 = base_shunts.iloc[:-3].copy()
    shunts2_path = str(tmp / "shunts2.csv")
    shunts2.to_csv(shunts2_path, sep=";", index=False)
    lines2 = base_lines.iloc[:-1].copy()
    lines2_path = str(tmp / "lines2.csv")
    lines2.to_csv(lines2_path, sep=";", index=False)

    return [
        (p0, _BASE_LINES, _BASE_SHUNTS, _BASE_SECONDARY_VOLTAGE_CONTROL, _CFG),
        (p1, _BASE_LINES, shunts1_path, _BASE_SECONDARY_VOLTAGE_CONTROL, _CFG),
        (p2, lines2_path, shunts2_path, _BASE_SECONDARY_VOLTAGE_CONTROL, _CFG),
    ]
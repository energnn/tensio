# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""A decision that leaves a monitored bus with nothing connected (both lines feeding a dead-end substation opened)
removes that bus from the network's bus view (bus-breaker topology). The score reads it as NaN, like a bus cut off
from the main component, and leaves it out; the gradient leaves it out of the adjoint instead of failing, on
ieee118."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tensio.process import TensioProcess
from tests.from_files import process_from_files

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_FILES = dict(
    network_path=os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm"),
    lines_path=os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv"),
    shunts_path=os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv"),
    secondary_voltage_control_path=os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv"),
)
_CFG = DictConfig({
    "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
    "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
    "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 1.0},
    "loss": {"min_nominal_v": 200.0, "epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
})


def _zero(process: TensioProcess) -> SimpleNamespace:
    return SimpleNamespace(hyper_edge_sets={f.key: SimpleNamespace(feature_array=np.zeros((len(f.df), 1)))
                                            for f in process.families})


def _empty_a_monitored_bus(process: TensioProcess) -> str:
    """Disconnect everything at the voltage level of a monitored bus no lever touches (so injecting a decision
    does not reconnect it), and return that bus."""
    net = process.network
    levers = set(process.controllable_lines.df.index) | set(process.controllable_shunts.df.index)
    bus_vl = net.get_buses(attributes=["voltage_level_id"]).voltage_level_id
    branches = net.get_branches(attributes=["voltage_level1_id", "voltage_level2_id"])
    injections = {kind: getter(attributes=["voltage_level_id"]) for kind, getter in
                  [("generators", net.get_generators), ("loads", net.get_loads),
                   ("shunt_compensators", net.get_shunt_compensators)]}
    for bus in process.loss.bus_to_optimize.index:
        vl = bus_vl[bus]
        at_vl = branches[(branches.voltage_level1_id == vl) | (branches.voltage_level2_id == vl)].index
        here = {kind: df[df.voltage_level_id == vl].index for kind, df in injections.items()}
        if levers & (set(at_vl) | set(here["shunt_compensators"])):
            continue
        lines = net.get_lines(attributes=[]).index
        for ids, update in [(at_vl[at_vl.isin(lines)], net.update_lines),
                            (at_vl[~at_vl.isin(lines)], net.update_2_windings_transformers)]:
            if len(ids):
                update(pd.DataFrame({"connected1": False, "connected2": False}, index=pd.Index(ids, name="id")))
        for kind, ids in here.items():
            if len(ids):
                getattr(net, f"update_{kind}")(pd.DataFrame({"connected": False}, index=pd.Index(ids, name="id")))
        assert bus not in net.get_buses(attributes=[]).index
        return bus
    raise AssertionError("no monitored bus without a lever in ieee118")


def test_a_bus_left_with_nothing_connected_is_out_of_the_score_and_the_gradient():
    process = process_from_files(**_FILES, cfg=_CFG)
    bus = _empty_a_monitored_bus(process)

    score, info = process.get_score(decision=_zero(process), step_with_metrics=True)
    assert info["compute_score"]["converged"] and np.isfinite(score)
    v, *_ = process.loss.monitored_outputs(process.network)
    monitored = process.loss.bus_to_optimize.index
    assert np.isnan(v[monitored.get_loc(bus)]) and np.isfinite(v).any()  # the buses behind it are cut off too

    gradient, ginfo = process.get_gradient(decision=_zero(process), step_with_metrics=True)
    assert not ginfo["compute_gradient"].get("retreat"), ginfo["compute_gradient"].get("error")
    for hes in gradient.hyper_edge_sets.values():
        assert np.isfinite(np.asarray(hes.feature_array)).all()

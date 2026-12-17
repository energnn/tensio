# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for tensio.examples: the IEEE networks of pypowsybl, with the voltage limits they lack."""
import numpy as np
import pypowsybl.network as pn
import pytest

from tensio import TensioProblem, examples

_NAMES = ["create_ieee14", "create_ieee30", "create_ieee57", "create_ieee118"]


@pytest.mark.parametrize("name", _NAMES)
def test_is_the_pypowsybl_network_with_voltage_limits(name):
    """Every voltage level of pypowsybl's network, with its two limits at the band around its nominal voltage."""
    voltage_levels = getattr(examples, name)().get_voltage_levels(
        attributes=["nominal_v", "low_voltage_limit", "high_voltage_limit"])
    assert list(voltage_levels.index) == list(getattr(pn, name)().get_voltage_levels().index)
    np.testing.assert_allclose(voltage_levels.low_voltage_limit, (1 - examples.VOLTAGE_BAND) * voltage_levels.nominal_v)
    np.testing.assert_allclose(voltage_levels.high_voltage_limit, (1 + examples.VOLTAGE_BAND) * voltage_levels.nominal_v)


@pytest.mark.parametrize("name", _NAMES)
def test_has_voltages_out_of_their_limits(name):
    """What the limits are for: at the zero decision, the loss has voltages to bring back within their limits,
    which it has none of on pypowsybl's network."""
    def voltage_metrics(network: pn.Network) -> tuple[float, int]:
        problem = TensioProblem(network)
        _, info = problem.get_score(decision=problem.get_zero_decision()[0], step_with_metrics=True)
        metrics = info["compute_score"]
        return metrics["bus_voltage_score"], metrics["other"]["n_bus_v_low"] + metrics["other"]["n_bus_v_high"]

    score, n_out = voltage_metrics(getattr(examples, name)())
    assert score > 0 and n_out > 0
    assert voltage_metrics(getattr(pn, name)()) == (0, 0)

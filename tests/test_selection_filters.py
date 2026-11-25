# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The operator-specific selection filters are opt-in config, not hardcoded rules.

``select_monitored_elements`` takes ``countries`` and ``exclude_voltage_level_id_regex`` (both off by
default), and the border reduction takes its home area from the same ``objective_function.countries``.
Runs on the real IEEE-118 fixture, whose substations all carry a country and some of whose monitored
voltage levels have ids starting with ``.``, ``Z`` or a digit.
"""
import os

import pandas as pd
import pypowsybl.network as pn
import pytest
from omegaconf import DictConfig

from tensio.preparation._reduction import reduce_to_border, voltage_levels_to_keep
from tensio.process import TensioProcess
from tensio.process.objective.selection import SELECTION_KEYS, select_monitored_elements

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_NETWORK = os.path.join(_DATA, "networks", "ieee118.xiidm")
_ID_REGEX = "^[.Z0-9]"


@pytest.fixture
def network() -> pn.Network:
    return pn.load(_NETWORK)


def _monitored_vls(network: pn.Network, **selection) -> set[str]:
    buses = select_monitored_elements(network, **selection).buses
    return set(network.get_buses(attributes=["voltage_level_id"]).loc[buses.index, "voltage_level_id"])


def _home_country(network: pn.Network) -> str:
    countries = network.get_substations(attributes=["country"]).country.unique()
    assert len(countries) == 1, "the fixture is expected to hold one country"
    return countries[0]


def test_new_keys_are_selection_only():
    """Left out of SELECTION_KEYS they would be forwarded to ObjectiveFunction.__init__ (TypeError)."""
    assert {"countries", "exclude_voltage_level_id_regex"} <= set(SELECTION_KEYS)


def test_voltage_level_id_regex(network):
    """Off by default (the matching voltage levels are monitored); when set, it drops exactly them."""
    default = _monitored_vls(network)
    matching = {vl for vl in default if pd.Series([vl]).str.match(_ID_REGEX).iloc[0]}
    assert matching, f"the fixture should hold monitored voltage levels matching {_ID_REGEX!r}"
    assert _monitored_vls(network, exclude_voltage_level_id_regex=_ID_REGEX) == default - matching


def test_countries_filter(network):
    home = _home_country(network)
    default = _monitored_vls(network)
    assert _monitored_vls(network, countries=[home]) == default
    assert _monitored_vls(network, countries=home) == default  # a bare string is one country, not its letters
    abroad = "BE" if home != "BE" else "DE"
    assert _monitored_vls(network, countries=[abroad]) == set()

    # Move the substation of one monitored voltage level abroad: only the home-country filter drops it.
    vls = network.get_voltage_levels(attributes=["substation_id"])
    moved_sub = vls.loc[min(default), "substation_id"]
    network.update_substations(pd.DataFrame({"country": [abroad]}, index=[moved_sub]))
    moved = set(vls.index[vls.substation_id == moved_sub]) & default
    assert _monitored_vls(network) == default
    assert _monitored_vls(network, countries=[home]) == default - moved
    assert _monitored_vls(network, countries=[home, abroad]) == default


def test_reduction_home_countries(network):
    """A bare string is one home country; an unknown home country is an error, not an empty network."""
    home = _home_country(network)
    assert voltage_levels_to_keep(network, home_countries=home) == voltage_levels_to_keep(network, [home])
    with pytest.raises(ValueError, match="no voltage level found"):
        reduce_to_border(network, home_countries=["BE" if home != "BE" else "DE"], n_hops=1)


def test_reduction_requires_countries():
    """The border reduction's home area is objective_function.countries: no countries, no reduction."""
    cfg = DictConfig({
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 0.2},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 0.4},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "objective_function": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    })
    with pytest.raises(ValueError, match="objective_function.countries"):
        TensioProcess.build_from_files(
            network_path=_NETWORK,
            lines_path=os.path.join(_DATA, "config", "controllable_lines.csv"),
            shunts_path=os.path.join(_DATA, "config", "controllable_shunts.csv"),
            secondary_voltage_control_path=os.path.join(_DATA, "config", "secondary_voltage_control_zones.csv"),
            cfg=cfg, reduce_border_hops=2,
        )

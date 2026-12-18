# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The operator-specific selection filters are opt-in config, not hardcoded rules.

``select_monitored_elements`` takes ``countries`` and ``exclude_voltage_level_id_regex`` (both off by
default), and the border reduction takes its home area from the same ``loss.selection.countries``.
Runs on the real IEEE-118 fixture, whose substations all carry a country and some of whose monitored
voltage levels have ids starting with ``.``, ``Z`` or a digit.
"""
import os

import pandas as pd
import pypowsybl.network as pn
import pytest

from tensio.process import LossSelection
from tensio.process.objective.loss import select_monitored_elements
from tensio.reduction import (
    reduce_around,
    reduce_to_border,
    voltage_levels_around,
    voltage_levels_to_keep,
)

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_NETWORK = os.path.join(_DATA, "networks", "ieee118.xiidm")
_ID_REGEX = "^[.Z0-9]"


@pytest.fixture
def network() -> pn.Network:
    return pn.load(_NETWORK)


def _monitored_vls(network: pn.Network, **selection) -> set[str]:
    buses = select_monitored_elements(network, **selection).bus_to_optimize
    return set(network.get_buses(attributes=["voltage_level_id"]).loc[buses.index, "voltage_level_id"])


def _home_country(network: pn.Network) -> str:
    countries = network.get_substations(attributes=["country"]).country.unique()
    assert len(countries) == 1, "the fixture is expected to hold one country"
    return countries[0]


def test_loss_selection_filters_are_those_of_the_selection_function(network):
    """The filters of a LossSelection are the keyword arguments of ``select_monitored_elements``, and a
    selection left to its filters selects what the function does."""
    selection = LossSelection(min_nominal_v=200.0, countries="FR")
    assert selection.filters()["countries"] == ["FR"]  # a bare country, or a config's sequence: a plain list
    expected = select_monitored_elements(network, **selection.filters())
    selected = selection.select(network)
    for name in expected._fields:
        assert getattr(selected, name).index.equals(getattr(expected, name).index), name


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


def test_reduce_around_any_voltage_levels(network):
    """The reduction is not tied to countries: any set of voltage levels is a home area."""
    home = sorted(network.get_voltage_levels(attributes=[]).index)[:5]
    assert voltage_levels_around(network, home, n_hops=0) == home
    one_hop = voltage_levels_around(network, home, n_hops=1)
    assert set(home) < set(one_hop) < set(network.get_voltage_levels(attributes=[]).index)
    with pytest.raises(ValueError, match="not in the network"):
        voltage_levels_around(network, ["NOT_A_VOLTAGE_LEVEL"])

    stats = reduce_around(network, home, n_hops=1)
    assert sorted(network.get_voltage_levels(attributes=[]).index) == one_hop
    assert stats["vl_after"] == len(one_hop)

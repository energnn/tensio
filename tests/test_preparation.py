# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Preparation invariants — detect the class of bug where prep rewrites a shunt's activation state."""
import os

import pandas as pd
import pypowsybl.loadflow as pp_lf
import pypowsybl.network as pn
import pytest

from tensio.process.objective.levers.preparation import _initialize_shunts, set_missing_regulated_sides

_NET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "networks", "ieee118.xiidm")


def _two_shunts():
    n = pn.load(_NET)
    sh = n.get_shunt_compensators()
    if len(sh) < 2:
        pytest.skip("network has fewer than 2 shunt compensators")
    return n, list(sh.index[:2])


def test_prep_preserves_deactivated_section_count():
    """Regression for the section_count bug: preparation must PRESERVE a connected shunt's section_count
    (the activation lever acts on section_count, 0 = deactivated), NOT overwrite it with int(connected).

    Detection recipe: deactivate connected shunts (section_count=0), run prep, assert they stay 0. The old
    `section_count = int(connected)` reactivated them to 1 -> this test would have caught it.
    """
    n, ids = _two_shunts()
    n.update_shunt_compensators(pd.DataFrame({"connected": [True, True], "section_count": [0, 0]}, index=ids))
    _initialize_shunts(network=n, shunt_ids=pd.Index(ids))
    after = n.get_shunt_compensators().loc[ids]
    assert bool(after["connected"].all()), "prep must connect all controllable shunts"
    assert (after["section_count"] == 0).all(), (
        "prep reactivated a deactivated shunt (the old `section_count = int(connected)` bug): "
        f"{after['section_count'].tolist()}"
    )


def test_prep_keeps_active_section_count():
    """A connected, active shunt (section_count=1) stays active — the common case is unchanged."""
    n, ids = _two_shunts()
    maxs = n.get_shunt_compensators().loc[ids, "max_section_count"].astype(int).tolist()
    if any(m < 1 for m in maxs):
        pytest.skip("chosen shunts cannot hold section_count=1")
    n.update_shunt_compensators(pd.DataFrame({"connected": [True, True], "section_count": [1, 1]}, index=ids))
    _initialize_shunts(network=n, shunt_ids=pd.Index(ids))
    after = n.get_shunt_compensators().loc[ids]
    assert (after["section_count"] == 1).all(), after["section_count"].tolist()


def test_prep_disconnected_shunt_becomes_connected_zero():
    """A DISCONNECTED shunt contributes nothing, so once prep connects it, section_count must be 0 —
    otherwise connecting silently activates its sections. So disconnected + section_count=1 -> connected + 0.
    """
    n, ids = _two_shunts()
    maxs = n.get_shunt_compensators().loc[ids, "max_section_count"].astype(int).tolist()
    if any(m < 1 for m in maxs):
        pytest.skip("chosen shunts cannot hold section_count=1")
    n.update_shunt_compensators(pd.DataFrame({"connected": [False, False], "section_count": [1, 1]}, index=ids))
    _initialize_shunts(network=n, shunt_ids=pd.Index(ids))
    after = n.get_shunt_compensators().loc[ids]
    assert bool(after["connected"].all()), "prep must connect the shunts"
    assert (after["section_count"] == 0).all(), (
        "a connected-from-disconnected shunt must contribute nothing (section_count=0): "
        f"{after['section_count'].tolist()}"
    )


def test_non_regulating_ratio_tap_changers_get_a_regulated_side():
    """IEEE-300 has two non-regulating ratio tap changers without a regulated terminal, which makes the per-unit
    tap-changer read (and so the per-unit graph conversion) raise. After the step every one has a side, the
    per-unit read works, the regulating ones are untouched and the load flow still converges."""
    n = pn.create_ieee300()
    before = n.get_ratio_tap_changers(attributes=["regulating", "regulated_side"])
    missing = before.index[before["regulated_side"] == ""]
    assert len(missing) and not before.loc[missing, "regulating"].any()

    set_missing_regulated_sides(n)

    after = n.get_ratio_tap_changers(attributes=["regulating", "regulated_side"])
    assert (after.loc[missing, "regulated_side"] == "TWO").all()
    pd.testing.assert_frame_equal(after.drop(missing), before.drop(missing))
    n.per_unit = True
    assert len(n.get_ratio_tap_changers(all_attributes=True)) == len(before)
    n.per_unit = False
    assert pp_lf.run_ac(n)[0].status == pp_lf.ComponentStatus.CONVERGED

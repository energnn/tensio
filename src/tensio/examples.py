# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Example networks to try tensio on: the IEEE networks of pypowsybl, with the voltage limits they lack.

The IEEE networks of pypowsybl carry no voltage limit. The loss then finds no voltage to bring back within
its limits on them, and a problem made from one only minimises its Joule losses. The networks here are the
same ones, each of their voltage levels given a low and a high voltage limit, :data:`VOLTAGE_BAND` away from
its nominal voltage, which leaves some of their buses out of their limits::

    problem = TensioProblem(create_ieee118())

They are named as in :mod:`pypowsybl.network`. Like pypowsybl's, they carry no current limit: the current
term of the loss stays at zero on them.
"""
import pypowsybl.network as pn

#: How far the two voltage limits of a voltage level are from its nominal voltage, as a fraction of it.
VOLTAGE_BAND = 0.05


def _with_voltage_limits(network: pn.Network) -> pn.Network:
    """*network*, each of its voltage levels given the two limits :data:`VOLTAGE_BAND` away from its nominal
    voltage."""
    nominal_v = network.get_voltage_levels(attributes=["nominal_v"]).nominal_v
    network.update_voltage_levels(id=nominal_v.index, low_voltage_limit=(1 - VOLTAGE_BAND) * nominal_v,
                                  high_voltage_limit=(1 + VOLTAGE_BAND) * nominal_v)
    return network


def create_ieee14() -> pn.Network:
    """The IEEE 14-bus network of pypowsybl, with voltage limits."""
    return _with_voltage_limits(pn.create_ieee14())


def create_ieee30() -> pn.Network:
    """The IEEE 30-bus network of pypowsybl, with voltage limits."""
    return _with_voltage_limits(pn.create_ieee30())


def create_ieee57() -> pn.Network:
    """The IEEE 57-bus network of pypowsybl, with voltage limits."""
    return _with_voltage_limits(pn.create_ieee57())


def create_ieee118() -> pn.Network:
    """The IEEE 118-bus network of pypowsybl, with voltage limits."""
    return _with_voltage_limits(pn.create_ieee118())

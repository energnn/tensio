# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""All the levers of a problem, tied to its network: which elements a decision acts on, how a delta becomes a
physical action, and what the gradient relaxes."""
from collections.abc import Sequence

import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph

from .generators import ControllableGenerators, voltage_regulating_generators
from .lines import ControllableLines
from .parameters import LeverParameters
from .preparation import (
    GENERATORS_ID_COLUMN,
    LINES_ID_COLUMN,
    SHUNTS_ID_COLUMN,
    ZONES_ID_COLUMN,
    _keep_existing_rows,
    _with_index,
    prepare_network,
)
from .secondary_voltage_control import ControllableSecondaryVoltageControlZones
from .selection import FamilySelection, LeverSelection
from .shunts import ControllableShunts

#: The lever families, in decision order.
FAMILIES = (ControllableShunts, ControllableLines, ControllableSecondaryVoltageControlZones, ControllableGenerators)


def _lever_table(selection: FamilySelection, id_column: str) -> pd.DataFrame:
    """An explicit lever selection as the table :func:`~tensio.process.objective.levers.preparation.prepare_network` reads: a table
    passes through, a list of ids (``False`` = none) becomes an empty table indexed by them."""
    if isinstance(selection, pd.DataFrame):
        return selection
    if selection is False:
        selection = []
    if isinstance(selection, (str, bool)) or selection is None:
        raise TypeError(f"Expected True, False, a list of ids or a table to select {id_column!r}, "
                        f"got {selection!r}")
    return pd.DataFrame(index=pd.Index(list(selection), name=id_column))


class Levers:
    """The levers of a network, the first of the objective's three blocks: all the families a decision acts
    on, shunt compensators (on/off), lines (on/off, experimental), secondary voltage control zones (continuous
    target voltage) and generators (continuous voltage setpoint, within the voltage limits).

    They hold the two halves of their description, tied to the network: the families their
    :class:`~tensio.process.objective.levers.selection.LeverSelection` chose (``controllable_shunts``,
    ``controllable_lines``, ``controllable_secondary_voltage_control_zones`` and ``controllable_generators``,
    whose ``df`` lists the levers), and their :attr:`parameters`. :meth:`build` makes them from that
    description, which :meth:`TensioProblem.create <tensio.problem.TensioProblem.create>` does. The object
    maps a decision to its physical action (:meth:`inject_decision`).

    :param families: The built families, in decision order (:data:`FAMILIES`).
    """

    def __init__(self, families: Sequence):
        #: The families, in decision order.
        self.families = tuple(families)
        for family in self.families:
            setattr(self, family.key, family)

    @classmethod
    def build(cls, network: pn.Network, selection: LeverSelection | None = None,
              parameters: LeverParameters | None = None) -> "Levers":
        """The levers *selection* chooses on *network*, moved as *parameters* says (``None`` = their
        defaults). The network is prepared **in place** for them
        (:func:`~tensio.process.objective.levers.preparation.prepare_network`: controllable shunts connected,
        zones imported)."""
        selection = LeverSelection() if selection is None else selection
        if not isinstance(selection, LeverSelection):
            raise TypeError(f"Expected a LeverSelection to choose the levers, got {selection!r}")
        lines, shunts, zones = selection.lines, selection.shunts, selection.zones
        # Which levers: every element of the network, none, or an explicit selection.
        if lines is True:
            lines = network.get_lines(attributes=[]).index
        if shunts is True:
            model_type = network.get_shunt_compensators(attributes=["model_type"])["model_type"]
            shunts = model_type.index[model_type == "LINEAR"]
        # Only a table DEFINES zones (pilot, units); anything else selects among the network's own.
        zones_definition = zones if isinstance(zones, pd.DataFrame) else None

        network, zones_df, shunts_df, lines_df = prepare_network(
            network=network, secondary_voltage_control_df=zones_definition,
            shunts_df=_lever_table(shunts, SHUNTS_ID_COLUMN), lines_df=_lever_table(lines, LINES_ID_COLUMN))
        if zones is False:
            zones_df = zones_df.iloc[:0]
        elif zones_definition is None and zones is not True:
            zones_df = zones_df.loc[zones_df.index.isin(_lever_table(zones, ZONES_ID_COLUMN).index)]
        # The generators after the zones: the units a zone drives are known once the zones are imported.
        generators = selection.generators
        if generators is True:
            generators = voltage_regulating_generators(network)
        generators_df = _keep_existing_rows(
            _with_index(_lever_table(generators, GENERATORS_ID_COLUMN), GENERATORS_ID_COLUMN),
            network.get_generators(attributes=[]).index, label="controllable generators")

        levers = cls((
            ControllableShunts.build(network=network, shunts_df=shunts_df),
            ControllableLines.build(network=network, lines_df=lines_df),
            ControllableSecondaryVoltageControlZones.build(network=network, secondary_voltage_control_df=zones_df),
            ControllableGenerators.build(network=network, generators_df=generators_df),
        ))
        levers.parameters = LeverParameters() if parameters is None else parameters
        return levers

    @property
    def parameters(self) -> LeverParameters:
        """How a decision moves each family (factors, ``beta``, ``max_logit``, ``lookahead``), which each
        family holds as its own ``parameters``. Setting them replaces all of them and leaves the levers
        themselves, hence the shape of a decision, as they are."""
        return LeverParameters(**{family.name: family.parameters for family in self.families})

    @parameters.setter
    def parameters(self, parameters: LeverParameters) -> None:
        if not isinstance(parameters, LeverParameters):
            raise TypeError(f"Expected LeverParameters, got {parameters!r}")
        for family in self.families:
            family.parameters = getattr(parameters, family.name)

    def inject_decision(self, decision: Graph, network: pn.Network) -> None:
        """Apply *decision* to *network*: each family turns its deltas into its physical action (switch
        the shunts (and the lines, when there are any) on the sign of their logit, move the zones' target voltage and the generators'
        voltage setpoint)."""
        for family in self.families:
            family.inject_decision(decision.hyper_edge_sets[family.key], network)

    def metric_values(self, decision: Graph) -> dict:
        """Physical lever values for the batch metrics, keyed by decision key (each family's ``metric_values``)."""
        return {family.key: family.metric_values(decision.hyper_edge_sets[family.key])
                for family in self.families}

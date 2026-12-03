# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The selection of the levers: which elements a decision acts on."""
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

#: How one lever family is chosen: ``True`` = every element the network has, ``False`` = none, or an explicit
#: selection, a list of ids or a table.
FamilySelection = bool | Sequence[str] | pd.DataFrame


@dataclass(frozen=True, eq=False)
class LeverSelection:
    """Which elements a decision acts on, one field per lever family (its ``name``): the half of the levers'
    description that fixes the shape of the context and of the decision, so it is chosen once, when the
    problem is created, and stays with it. The other half,
    :class:`~tensio.process.objective.levers.parameters.LeverParameters`, is what a run may still change. It
    reads straight from a config section: ``LeverSelection(**cfg.levers.selection)``.

    ``LeverSelection()`` opens every linear shunt compensator, every secondary voltage control zone the
    network carries and every voltage-regulating generator no zone drives. Each family takes ``True`` (all),
    ``False`` (none) or an explicit selection, a list of ids or a table.

    .. note::
        The lines (on/off) are a fourth family, OFF by default and not usable as it stands: a disconnected
        line has no gradient (OpenLoadFlow gives none for an open branch,
        https://github.com/powsybl/powsybl-open-loadflow/issues/1617), so a line a descent opens never gets
        the signal to close again. ``lines`` is kept for the experiments on it only.

    :param shunts: ``True`` = every linear shunt compensator of the network; or a list of shunt ids; or a
        table indexed by (or with a column) ``shunt_id``.
    :param lines: Experimental, ``False`` (no line lever) by default, see the note above. ``True`` = every
        line of the network; or a list of line ids; or a table indexed by (or with a column) ``line_id``.
    :param zones: ``True`` = every secondary voltage control zone the network already carries (its
        ``secondaryVoltageControl`` extension); or a list of zone names among those; or a table with the
        columns ``zone_name``, ``voltage_level_id``, ``active_units``, ``inactive_units``, which DEFINES the
        zones and is imported into the network, replacing any it carries. ``False`` gives no zone lever and
        leaves the network's secondary voltage control untouched.
    :param generators: ``True`` = every generator regulating voltage that does not participate in a secondary
        voltage control zone (a zone sets the setpoint of its participating units); or a list of generator
        ids; or a table indexed by (or with a column) ``generator_id``. Listed generators that do not regulate
        voltage, or that a zone drives, are dropped. The gradient of a generator close to a zone's pilot point
        is wrong (see the warning of
        :class:`~tensio.process.objective.levers.generators.ControllableGenerators`).
    """

    shunts: FamilySelection = True
    lines: FamilySelection = False
    zones: FamilySelection = True
    generators: FamilySelection = True

    @classmethod
    def from_csv(
        cls,
        *,
        shunts_path: str | None = None,
        lines_path: str | None = None,
        secondary_voltage_control_path: str | None = None,
        generators_path: str | None = None,
    ) -> "LeverSelection":
        """The levers listed in semicolon-separated CSV files, each the table its family takes as a selection;
        a path left to ``None`` takes the family's default."""
        paths = {"shunts": shunts_path, "lines": lines_path, "zones": secondary_voltage_control_path,
                 "generators": generators_path}
        return cls(**{family: pd.read_csv(path, sep=";") for family, path in paths.items() if path is not None})

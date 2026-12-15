# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""All the levers of a problem, the counterpart of the objective: which elements a decision acts on, how a
delta becomes a physical action, and what the gradient relaxes."""
import copy
import logging
from collections.abc import Mapping, Sequence

import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph

from .generators import ControllableGenerators, voltage_regulating_generators
from .lines import ControllableLines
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
from .shunts import ControllableShunts

#: How a lever family is chosen: ``True`` = every element the network has, ``False`` = none, or an explicit
#: selection, a list of ids or a table.
logger = logging.getLogger("tensio")

LeverSelection = bool | Sequence[str] | pd.DataFrame

#: The lever families, in decision order.
FAMILIES = (ControllableShunts, ControllableLines, ControllableSecondaryVoltageControlZones, ControllableGenerators)


def _lever_table(selection: LeverSelection, id_column: str) -> pd.DataFrame:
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
    """The levers a decision acts on, all families together: shunt compensators (on/off), secondary voltage
    control zones (continuous target voltage) and generators (continuous voltage setpoint, within the voltage
    limits).

    ``Levers()`` opens every linear shunt compensator, every secondary voltage control zone the network
    carries and every voltage-regulating generator no zone drives, with the default relaxation. Each of these
    families takes ``True`` (all, the default), ``False`` (none) or an explicit selection, a list of ids or a
    table.

    .. note::
        The lines (on/off) are a fourth family, OFF by default and not usable as it stands: a disconnected
        line has no gradient (OpenLoadFlow gives none for an open branch,
        https://github.com/powsybl/powsybl-open-loadflow/issues/1617), so a line a descent opens never gets
        the signal to close again. ``controllable_lines`` and the ``*_lines_*`` parameters below are kept
        for the experiments on it only.

    Like the objective, it is first a description, then tied to a network: :meth:`bound` prepares the
    network and builds the families, which :meth:`TensioProblem.create <tensio.problem.TensioProblem.create>`
    does. Once bound, ``controllable_shunts``, ``controllable_lines``,
    ``controllable_secondary_voltage_control_zones`` and ``controllable_generators`` are the families themselves (their ``df`` lists the
    levers, their attributes are the parameters below, adjustable at any time), and the object maps a
    decision to its physical action (:meth:`inject_decision`).

    :param controllable_shunts: ``True`` = every linear shunt compensator of the network; or a list of
        shunt ids; or a table indexed by (or with a column) ``shunt_id``.
    :param controllable_lines: Experimental, ``False`` (no line lever) by default, see the note above.
        ``True`` = every line of the network; or a list of line ids; or a table indexed by (or with a
        column) ``line_id``.
    :param controllable_secondary_voltage_control_zones: ``True`` = every zone the network already carries
        (its ``secondaryVoltageControl`` extension); or a list of zone names among those; or a table with
        the columns ``zone_name``, ``voltage_level_id``, ``active_units``, ``inactive_units``, which DEFINES
        the zones and is imported into the network, replacing any it carries. ``False`` gives no zone lever
        and leaves the network's secondary voltage control untouched.
    :param controllable_generators: ``True`` = every generator regulating voltage that does not participate
        in a secondary voltage control zone (a zone sets the setpoint of its participating units); or a list
        of generator ids; or a table indexed by (or with a column) ``generator_id``. Listed generators that
        do not regulate voltage, or that a zone drives, are dropped. The gradient of a generator close to
        a zone's pilot point is wrong (see the warning of
        :class:`~tensio.process.objective.levers.generators.ControllableGenerators`).
    :param init_shunt_factor: A shunt's logit at a zero decision is ``±init_shunt_factor`` (on / off).
    :param delta_shunt_factor: Logit per unit of decision; a shunt is on when its logit is positive.
    :param shunts_beta: Weight of the shunts' relaxed (straight-through sigmoid) gradient.
    :param shunts_max_logit: Bound on a shunt's logit, which stops at ``±shunts_max_logit`` instead of drifting
        to where the relaxed gradient has faded (``inf`` leaves it free).
    :param shunts_lookahead: Step the gradient looks ahead to check the shunts about to switch, 1 by default, to set to
        the descent's learning rate; 0 turns the check off
        (:func:`~tensio.process.objective.gradient.decision_gradient`).
    :param init_lines_factor: (Lines, experimental.) A line's logit at a zero decision (positive = connected).
    :param delta_lines_factor: Logit per unit of decision; a line is connected when its logit is positive.
    :param lines_beta: Weight of the lines' relaxed gradient.
    :param lines_max_logit: Same as ``shunts_max_logit``, for the lines.
    :param lines_lookahead: Same as ``shunts_lookahead``, for the lines.
    :param init_svc_zones_factor: Factor on a zone's target voltage at a zero decision.
    :param delta_svc_zones_factor: kV of target voltage per unit of decision (0 freezes the family).
    :param svc_zones_beta: Weight of the zones' gradient.
    :param init_generators_factor: Factor on a generator's voltage setpoint at a zero decision.
    :param delta_generators_factor: Voltage setpoint per unit of decision, in per-unit of the nominal voltage
        (0.01: one unit of decision moves a setpoint by 1 %; 0 freezes the family). The setpoint stays within
        the voltage limits of the regulated bus.
    :param generators_beta: Weight of the generators' gradient.
    """

    def __init__(
        self,
        controllable_shunts: LeverSelection = True,
        controllable_lines: LeverSelection = False,
        controllable_secondary_voltage_control_zones: LeverSelection = True,
        controllable_generators: LeverSelection = True,
        *,
        init_shunt_factor: float = 1.0,
        delta_shunt_factor: float = 1.0,
        shunts_beta: float = 1.0,
        shunts_max_logit: float = 3.0,
        shunts_lookahead: float = 1.0,
        init_lines_factor: float = 1.0,
        delta_lines_factor: float = 1.0,
        lines_beta: float = 1.0,
        lines_max_logit: float = 3.0,
        lines_lookahead: float = 1.0,
        init_svc_zones_factor: float = 1.0,
        delta_svc_zones_factor: float = 1.0,
        svc_zones_beta: float = 1.0,
        init_generators_factor: float = 1.0,
        delta_generators_factor: float = 0.01,
        generators_beta: float = 1.0,
    ):
        self.controllable_shunts = controllable_shunts
        self.controllable_lines = controllable_lines
        self.controllable_secondary_voltage_control_zones = controllable_secondary_voltage_control_zones
        self.controllable_generators = controllable_generators
        #: Each family's constructor keywords, by family key, until the families are built.
        self._parameters: dict[str, dict] = {
            ControllableShunts.key: {"init_shunt_factor": init_shunt_factor, "delta_shunt_factor": delta_shunt_factor,
                                         "beta": shunts_beta, "max_logit": shunts_max_logit,
                                         "lookahead": shunts_lookahead},
            ControllableLines.key: {"init_lines_factor": init_lines_factor, "delta_lines_factor": delta_lines_factor,
                                        "beta": lines_beta, "max_logit": lines_max_logit,
                                        "lookahead": lines_lookahead},
            ControllableSecondaryVoltageControlZones.key: {
                "init_svc_zones_factor": init_svc_zones_factor, "delta_svc_zones_factor": delta_svc_zones_factor,
                "beta": svc_zones_beta},
            ControllableGenerators.key: {
                "init_generators_factor": init_generators_factor, "delta_generators_factor": delta_generators_factor,
                "beta": generators_beta},
        }
        #: The built families, in decision order; ``None`` until :meth:`bound`.
        self.families: tuple | None = None

    @classmethod
    def from_config(
        cls,
        cfg: Mapping | None = None,
        *,
        controllable_shunts: LeverSelection = True,
        controllable_lines: LeverSelection = False,
        controllable_secondary_voltage_control_zones: LeverSelection = True,
        controllable_generators: LeverSelection = True,
    ) -> "Levers":
        """The config form: *cfg* holds one section per family, named by its key (``controllable_shunts``,
        ``controllable_lines``, ``controllable_secondary_voltage_control_zones``,
        ``controllable_generators``), each with keyword arguments of that family (``delta_lines_factor``,
        ``beta``, ``max_logit``...). A missing section or key takes the default; other sections of *cfg*
        are ignored, and so is, with a warning, the ``alpha_reg`` of an older config (the prior it weighed
        is gone, ``max_logit`` bounds the logits instead)."""
        levers = cls(controllable_shunts, controllable_lines, controllable_secondary_voltage_control_zones,
                     controllable_generators)
        for family in FAMILIES:
            section = dict((cfg or {}).get(family.key) or {})
            if section.pop("alpha_reg", None) is not None:
                logger.warning("%s: 'alpha_reg' is ignored, the prior it weighed was removed (the logits are "
                               "bounded by 'max_logit' instead). Drop it from the config.", family.key)
            levers._parameters[family.key].update(section)
        return levers

    @classmethod
    def from_csv(
        cls,
        cfg: Mapping | None = None,
        *,
        shunts_path: str | None = None,
        lines_path: str | None = None,
        secondary_voltage_control_path: str | None = None,
        generators_path: str | None = None,
    ) -> "Levers":
        """The levers listed in semicolon-separated CSV files, with the parameters of *cfg*
        (:meth:`from_config`). Each file is the table its family takes as a selection (see the class); a path
        left to ``None`` takes the family's default."""
        paths = {
            ControllableShunts.key: shunts_path,
            ControllableLines.key: lines_path,
            ControllableSecondaryVoltageControlZones.key: secondary_voltage_control_path,
            ControllableGenerators.key: generators_path,
        }
        return cls.from_config(cfg, **{key: pd.read_csv(path, sep=";") for key, path in paths.items() if path is not None})

    @classmethod
    def from_families(cls, controllable_shunts: ControllableShunts, controllable_lines: ControllableLines,
                      controllable_secondary_voltage_control_zones: ControllableSecondaryVoltageControlZones,
                      controllable_generators: ControllableGenerators) -> "Levers":
        """Already-built families (a saved instance's) as bound levers."""
        levers = cls()
        levers._set_families(controllable_shunts, controllable_lines, controllable_secondary_voltage_control_zones,
                             controllable_generators)
        return levers

    def _set_families(self, *families) -> None:
        self.families = tuple(families)
        for family in families:
            setattr(self, family.key, family)

    def bound(self, network: pn.Network) -> "Levers":
        """A copy of these levers tied to *network*, which is prepared **in place** for them
        (:func:`~tensio.process.objective.levers.preparation.prepare_network`: controllable shunts connected, zones imported). These
        levers are left as they are, so one description can be bound to several networks."""
        if self.families is not None:
            raise RuntimeError("These levers are already tied to a network")
        lines, shunts = self.controllable_lines, self.controllable_shunts
        zones = self.controllable_secondary_voltage_control_zones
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
        generators = self.controllable_generators
        if generators is True:
            generators = voltage_regulating_generators(network)
        generators_df = _keep_existing_rows(
            _with_index(_lever_table(generators, GENERATORS_ID_COLUMN), GENERATORS_ID_COLUMN),
            network.get_generators(attributes=[]).index, label="controllable generators")

        bound = copy.copy(self)
        bound._set_families(
            ControllableShunts.build(network=network, shunts_df=shunts_df, cfg=self._parameters[ControllableShunts.key]),
            ControllableLines.build(network=network, lines_df=lines_df, cfg=self._parameters[ControllableLines.key]),
            ControllableSecondaryVoltageControlZones.build(
                network=network, secondary_voltage_control_df=zones_df,
                cfg=self._parameters[ControllableSecondaryVoltageControlZones.key]),
            ControllableGenerators.build(network=network, generators_df=generators_df,
                                         cfg=self._parameters[ControllableGenerators.key]),
        )
        return bound

    def parameters(self) -> dict[str, dict]:
        """How a decision moves each family (factors, ``beta``, ``max_logit``, ``lookahead``), by family key:
        the families' own values once bound, the ones given to the constructor before."""
        if self.families is None:
            return {key: dict(values) for key, values in self._parameters.items()}
        return {family.key: {name: getattr(family, name, default)
                             for name, default in self._parameters[family.key].items()}
                for family in self.families}

    def take_parameters(self, other: "Levers") -> None:
        """Take the :meth:`parameters` of *other*, all of them, and keep these levers' own selection (which
        elements a decision acts on, hence its shape). These levers must be tied to a network."""
        parameters = other.parameters()
        for family in self._bound_families():
            for name, value in parameters[family.key].items():
                setattr(family, name, value)

    def _bound_families(self) -> tuple:
        if self.families is None:
            raise RuntimeError("These levers are not tied to a network yet: use levers.bound(network), or pass "
                               "them to TensioProblem.create(network, levers=...)")
        return self.families

    def inject_decision(self, decision: Graph, network: pn.Network) -> None:
        """Apply *decision* to *network*: each family turns its deltas into its physical action (switch
        the shunts (and the lines, when there are any) on the sign of their logit, move the zones' target voltage and the generators'
        voltage setpoint)."""
        for family in self._bound_families():
            family.inject_decision(decision.hyper_edge_sets[family.key], network)

    def metric_values(self, decision: Graph) -> dict:
        """Physical lever values for the batch metrics, keyed by decision key (each family's ``metric_values``)."""
        return {family.key: family.metric_values(decision.hyper_edge_sets[family.key])
                for family in self._bound_families()}

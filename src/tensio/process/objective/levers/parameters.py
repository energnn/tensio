# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The parameters of the levers: how a decision moves them, the half of their description a run may still
change."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class BinaryLeverParameters:
    """How a decision moves an on/off family (shunts, lines): a lever is on when its logit
    ``z = z0 + δ·delta_factor`` is positive.

    :param init_factor: Scale of the logit ``z0`` at a zero decision: ``±init_factor`` for a shunt (on / off),
        ``init_factor`` for a line (connected).
    :param delta_factor: Logit per unit of decision.
    :param beta: Weight of the family's relaxed (straight-through sigmoid) gradient.
    :param max_logit: Bound on the logit, which stops at ``±max_logit`` instead of drifting to where the
        relaxed gradient has faded (``inf`` leaves it free).
    :param lookahead: Step the gradient looks ahead to check the levers about to switch, to set to the
        descent's learning rate; 0 turns the check off
        (:func:`~tensio.process.objective.gradient.decision_gradient`).
    """

    init_factor: float = 1.0
    delta_factor: float = 1.0
    beta: float = 1.0
    max_logit: float = 3.0
    lookahead: float = 1.0


@dataclass(frozen=True)
class ContinuousLeverParameters:
    """How a decision moves a continuous family (zone target voltages, generator voltage setpoints).

    :param init_factor: Factor on the target voltage or setpoint at a zero decision.
    :param delta_factor: What one unit of decision moves: kV of target voltage for a zone, per-unit of the
        nominal voltage for a generator (0.01 moves a setpoint by 1 %). 0 freezes the family.
    :param beta: Weight of the family's gradient.
    """

    init_factor: float = 1.0
    delta_factor: float = 1.0
    beta: float = 1.0


@dataclass(frozen=True)
class LeverParameters:
    """How a decision moves the levers, one field per lever family (its ``name``). A problem is created with
    them and keeps them, but a run may give its own to an instance built earlier. The other half of the
    levers' description, :class:`~tensio.process.objective.levers.selection.LeverSelection`, is fixed when the
    problem is created.

    It reads straight from a config section, ``LeverParameters(**cfg.levers.parameters)``, which refuses a
    key of the selection: a selection written in a run's config is an error, not a setting silently ignored.

    Each field is the family's parameters, or a mapping of the ones to change from that family's defaults:
    ``LeverParameters(shunts={"beta": 2.0}, generators={"delta_factor": 0.02})``.

    :param shunts: The shunt compensators (:class:`BinaryLeverParameters`).
    :param lines: The lines, experimental (:class:`BinaryLeverParameters`).
    :param zones: The secondary voltage control zones (:class:`ContinuousLeverParameters`), in kV of target voltage
        per unit of decision.
    :param generators: The generator voltage setpoints (:class:`ContinuousLeverParameters`), in per-unit of the
        nominal voltage per unit of decision: ``delta_factor`` is 0.01 by default. A setpoint stays within the
        voltage limits of its regulated bus.
    """

    shunts: BinaryLeverParameters = BinaryLeverParameters()
    lines: BinaryLeverParameters = BinaryLeverParameters()
    zones: ContinuousLeverParameters = ContinuousLeverParameters()
    generators: ContinuousLeverParameters = ContinuousLeverParameters(delta_factor=0.01)

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Mapping):
                # A mapping changes the family's defaults; an unknown key is refused by the constructor.
                value = type(field.default)(**{**asdict(field.default), **value})
                object.__setattr__(self, field.name, value)
            elif not isinstance(value, type(field.default)):
                raise TypeError(f"LeverParameters.{field.name} takes a {type(field.default).__name__} or a mapping "
                                f"of its fields, got {value!r}")

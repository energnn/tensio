# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Where an actor's problem comes from, and how a load that failed is reported back to the batch.

A source is what a batch hands each of its actors: ``label``, the name of its member, and ``load()``, which
returns the member's :class:`~tensio.problem.TensioProblem` and runs in the actor's process. Here, a network
(:class:`NetworkSource`); :mod:`tensio.feature_store` has the one that downloads an instance."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pypowsybl.network as pn

from ..problem import TensioProblem
from ..process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters


@dataclass(frozen=True, eq=False)
class NetworkSource:
    """A network and the description of its problem: the actor builds ``TensioProblem(network, ...)``. The
    network reaches the actor as a copy, so the caller's is left untouched."""

    network: pn.Network
    lever_selection: LeverSelection | None = None
    lever_parameters: LeverParameters | None = None
    simulation_parameters: SimulationParameters | None = None
    loss_selection: LossSelection | None = None
    loss_parameters: LossParameters | None = None

    @property
    def label(self) -> str:
        return str(self.network.id)

    def load(self) -> TensioProblem:
        return TensioProblem(
            self.network, lever_selection=self.lever_selection, lever_parameters=self.lever_parameters,
            simulation_parameters=self.simulation_parameters, loss_selection=self.loss_selection,
            loss_parameters=self.loss_parameters)


def network_sources(networks: Iterable[pn.Network], *,
                    lever_selection: LeverSelection | Sequence[LeverSelection] | None = None,
                    lever_parameters: LeverParameters | None = None,
                    simulation_parameters: SimulationParameters | None = None,
                    loss_selection: LossSelection | Sequence[LossSelection] | None = None,
                    loss_parameters: LossParameters | None = None) -> list[NetworkSource]:
    """One :class:`NetworkSource` per network. The parameters are those of all the networks; a selection is
    the same for all of them or, given as a sequence, one per network.

    :raises TypeError: If *networks* is one network.
    :raises ValueError: If a sequence of selections has not one selection per network.
    """
    if isinstance(networks, pn.Network):
        raise TypeError("Expected a list of networks, got one network: give [network].")
    networks = list(networks)
    lever_selections = _one_per_network(lever_selection, LeverSelection, len(networks))
    loss_selections = _one_per_network(loss_selection, LossSelection, len(networks))
    return [NetworkSource(network, lever_selection=levers, lever_parameters=lever_parameters,
                          simulation_parameters=simulation_parameters, loss_selection=loss,
                          loss_parameters=loss_parameters)
            for network, levers, loss in zip(networks, lever_selections, loss_selections)]


def _one_per_network(selection, kind: type, n_networks: int) -> list:
    if selection is None or isinstance(selection, kind):
        return [selection] * n_networks
    selections = list(selection)
    if len(selections) != n_networks:
        raise ValueError(f"Expected one {kind.__name__} or one per network ({n_networks}), got {len(selections)}.")
    return selections


@dataclass(frozen=True)
class InitResult:
    """What an actor returns from :meth:`TensioProblemRay.initialize
    <tensio.training.actor.TensioProblemRay.initialize>`: whether its source loaded, and why not."""

    success: bool
    name: str
    error_type: str | None = None
    error: str | None = None


def summarize_failures(results: list[InitResult], *, max_examples: int = 5) -> str:
    failures = [result for result in results if not result.success]
    by_type: dict[str, int] = {}
    examples = []
    for result in failures:
        error_type = result.error_type or "Error"
        by_type[error_type] = by_type.get(error_type, 0) + 1
        if len(examples) < max_examples:
            detail = f"{result.name}: {error_type}"
            if result.error:
                detail += f": {result.error}"
            examples.append(detail)
    type_counts = ", ".join(f"{error_type}={count}" for error_type, count in sorted(by_type.items()))
    suffix = "" if len(failures) <= max_examples else f"; +{len(failures) - max_examples} more"
    return f"types=[{type_counts}], examples=[{'; '.join(examples)}{suffix}]"

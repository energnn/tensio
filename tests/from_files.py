# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The test problems, from their files: a network file, the CSVs that list its levers
(:meth:`LeverSelection.from_csv <tensio.process.LeverSelection.from_csv>`) and the ``problem`` config, with one
section per block of the objective (``levers``, ``simulation``, ``loss``), each holding its ``selection`` and
its ``parameters``."""
from collections.abc import Mapping, Sequence

import pypowsybl.network as pn

from tensio.problem import TensioProblem
from tensio.process import (
    LeverParameters,
    LeverSelection,
    LossParameters,
    LossSelection,
    SimulationParameters,
    TensioProcess,
)
from tensio.training.batch import TensioProblemBatch


def _section(cfg: Mapping | None, block: str, half: str) -> Mapping:
    return ((cfg or {}).get(block) or {}).get(half) or {}


def lever_parameters(cfg: Mapping | None = None) -> LeverParameters:
    return LeverParameters(**_section(cfg, "levers", "parameters"))


def simulation_parameters(cfg: Mapping | None = None) -> SimulationParameters:
    return SimulationParameters(**_section(cfg, "simulation", "parameters"))


def loss_selection(cfg: Mapping | None = None) -> LossSelection:
    return LossSelection(**_section(cfg, "loss", "selection"))


def loss_parameters(cfg: Mapping | None = None) -> LossParameters:
    return LossParameters(**_section(cfg, "loss", "parameters"))


def run_parameters(cfg: Mapping | None = None) -> dict:
    """The parameters of the three blocks in *cfg*: what a run gives the loader and ``TensioProblem.load``."""
    return {"lever_parameters": lever_parameters(cfg), "simulation_parameters": simulation_parameters(cfg),
            "loss_parameters": loss_parameters(cfg)}


def descriptions(cfg: Mapping | None = None, **lever_paths) -> dict:
    """The descriptions of a problem, as the keyword arguments of ``TensioProblem``: the lever
    selection from the CSVs, the others from *cfg*."""
    return {"lever_selection": LeverSelection.from_csv(**lever_paths), "loss_selection": loss_selection(cfg),
            **run_parameters(cfg)}


def process_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProcess:
    return TensioProcess.build(network=pn.load(network_path), **descriptions(cfg, **lever_paths))


def problem_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProblem:
    return TensioProblem(pn.load(network_path), **descriptions(cfg, **lever_paths))


def batch_from_files(members: Sequence[tuple], **options) -> TensioProblemBatch:
    """The batch of *members*, each ``(network_path, lines_path, shunts_path, secondary_voltage_control_path,
    cfg)``: the problems :func:`problem_from_files` builds, here built by the actors of the batch. The lever
    selection is each member's own, read from its CSVs; the other descriptions come from the cfg, which the
    members share. *options* are those of :class:`~tensio.training.batch.TensioProblemBatch`."""
    cfg = members[0][4]
    assert all(member[4] is cfg for member in members), "the members of a batch share their cfg"
    return TensioProblemBatch(
        [pn.load(network_path) for network_path, *_ in members],
        lever_selection=[LeverSelection.from_csv(lines_path=lines_path, shunts_path=shunts_path,
                                                 secondary_voltage_control_path=zones_path)
                         for _, lines_path, shunts_path, zones_path, _ in members],
        loss_selection=loss_selection(cfg), **run_parameters(cfg), **options)

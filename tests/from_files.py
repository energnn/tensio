# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The test problems, from their files: a network file, the CSVs that list its levers
(:meth:`LeverSelection.from_csv <tensio.process.LeverSelection.from_csv>`) and the ``problem`` config, whose
``levers`` and ``loss`` sections each hold a ``selection`` and ``parameters``."""
from collections.abc import Mapping

import pypowsybl.network as pn

from tensio.problem import TensioProblem
from tensio.process import LeverParameters, LeverSelection, LossParameters, LossSelection, TensioProcess
from tensio.training.sources import FileSource


def _section(cfg: Mapping | None, block: str, half: str) -> Mapping:
    return ((cfg or {}).get(block) or {}).get(half) or {}


def lever_parameters(cfg: Mapping | None = None) -> LeverParameters:
    return LeverParameters(**_section(cfg, "levers", "parameters"))


def loss_selection(cfg: Mapping | None = None) -> LossSelection:
    return LossSelection(**_section(cfg, "loss", "selection"))


def loss_parameters(cfg: Mapping | None = None) -> LossParameters:
    return LossParameters(**_section(cfg, "loss", "parameters"))


def descriptions(cfg: Mapping | None = None, **lever_paths) -> dict:
    """The four descriptions of a problem, as the keyword arguments of ``TensioProblem.create``: the lever
    selection from the CSVs, the three others from *cfg*."""
    return {"lever_selection": LeverSelection.from_csv(**lever_paths), "lever_parameters": lever_parameters(cfg),
            "loss_selection": loss_selection(cfg), "loss_parameters": loss_parameters(cfg)}


def process_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProcess:
    return TensioProcess.build(network=pn.load(network_path), **descriptions(cfg, **lever_paths))


def problem_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProblem:
    return TensioProblem.create(pn.load(network_path), **descriptions(cfg, **lever_paths))


def file_source(network_path: str, lines_path: str | None = None, shunts_path: str | None = None,
                secondary_voltage_control_path: str | None = None, cfg: Mapping | None = None,
                name: str | None = None) -> FileSource:
    """The source of the problem :func:`problem_from_files` builds, for an actor to build it."""
    return FileSource(network_path, name=name, **descriptions(
        cfg, lines_path=lines_path, shunts_path=shunts_path,
        secondary_voltage_control_path=secondary_voltage_control_path))

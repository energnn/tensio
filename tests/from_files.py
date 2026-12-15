# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The test problems, from their files: a network file, the CSVs that list its levers
(:meth:`Levers.from_csv <tensio.process.Levers.from_csv>`) and the ``problem`` config that holds the lever
parameters and the loss."""
from collections.abc import Mapping

import pypowsybl.network as pn

from tensio.problem import TensioProblem
from tensio.process import Levers, Loss, TensioProcess
from tensio.process.objective.loss import loss_section
from tensio.training.sources import FileSource


def process_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProcess:
    return TensioProcess.build(network=pn.load(network_path), levers=Levers.from_csv(cfg, **lever_paths),
                               loss=Loss(**loss_section(cfg)))


def problem_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProblem:
    return TensioProblem.create(pn.load(network_path), levers=Levers.from_csv(cfg, **lever_paths),
                                loss=Loss(**loss_section(cfg)))


def file_source(network_path: str, lines_path: str | None = None, shunts_path: str | None = None,
                secondary_voltage_control_path: str | None = None, cfg: Mapping | None = None,
                name: str | None = None) -> FileSource:
    """The source of the problem :func:`problem_from_files` builds, for an actor to build it."""
    levers = Levers.from_csv(cfg, lines_path=lines_path, shunts_path=shunts_path,
                             secondary_voltage_control_path=secondary_voltage_control_path)
    return FileSource(network_path, levers=levers, loss=Loss(**loss_section(cfg)), name=name)

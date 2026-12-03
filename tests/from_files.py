# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The test problems, from their files: a network file, the semicolon-separated CSVs that list its levers and
the ``problem`` config that holds the lever parameters and the loss. Reading them is the caller's job, done
here once for the tests (:meth:`TensioProblem.create <tensio.problem.TensioProblem.create>` takes a network,
:class:`~tensio.process.Levers` and a :class:`~tensio.process.Loss`)."""
from collections.abc import Mapping

import pandas as pd
import pypowsybl.network as pn

from tensio.problem import TensioProblem
from tensio.process import Levers, Loss, TensioProcess
from tensio.process.objective.loss import loss_section
from tensio.training.sources import FileSource


def levers_from_files(cfg: Mapping | None = None, *, lines_path: str | None = None, shunts_path: str | None = None,
                      secondary_voltage_control_path: str | None = None,
                      generators_path: str | None = None) -> Levers:
    """The levers the CSVs list, with the parameters of *cfg*. A path left to ``None`` takes the family's
    default (every element the network has, and no line)."""
    def read(path: str | None, default: bool = True) -> "pd.DataFrame | bool":
        return default if path is None else pd.read_csv(path, sep=";")

    return Levers.from_config(
        cfg,
        controllable_shunts=read(shunts_path),
        controllable_lines=read(lines_path, default=False),
        controllable_secondary_voltage_control_zones=read(secondary_voltage_control_path),
        controllable_generators=read(generators_path),
    )


def process_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProcess:
    return TensioProcess.build(network=pn.load(network_path), levers=levers_from_files(cfg, **lever_paths),
                               loss=Loss(**loss_section(cfg)))


def problem_from_files(*, network_path: str, cfg: Mapping | None = None, **lever_paths) -> TensioProblem:
    return TensioProblem.create(pn.load(network_path), levers=levers_from_files(cfg, **lever_paths),
                                loss=Loss(**loss_section(cfg)))


def file_source(network_path: str, lines_path: str | None = None, shunts_path: str | None = None,
                secondary_voltage_control_path: str | None = None, cfg: Mapping | None = None,
                name: str | None = None) -> FileSource:
    """The source of the problem :func:`problem_from_files` builds, for an actor to build it."""
    levers = levers_from_files(cfg, lines_path=lines_path, shunts_path=shunts_path,
                               secondary_voltage_control_path=secondary_voltage_control_path)
    return FileSource(network_path, levers=levers, loss=Loss(**loss_section(cfg)), name=name)

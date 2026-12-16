# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Where an actor's problem comes from — raw grid files, a saved instance, or a feature-store download onto
the actor's own node — and how a load that failed is reported back to the batch."""
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pypowsybl.network as pn

from ..problem import TensioProblem
from ..process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters

if TYPE_CHECKING:
    from .actor import TensioProblemRay


@dataclass(frozen=True)
class FileSource:
    """A network file: the actor loads it and creates the problem (``TensioProblem.create``) with the
    selections and parameters of the three blocks, ``None`` for their defaults."""

    network_path: str
    lever_selection: LeverSelection | None = None
    lever_parameters: LeverParameters | None = None
    simulation_parameters: SimulationParameters | None = None
    loss_selection: LossSelection | None = None
    loss_parameters: LossParameters | None = None
    name: str | None = None  # default: the network path

    @property
    def label(self) -> str:
        return self.name or self.network_path

    def load(self, actor: "TensioProblemRay") -> TensioProblem:
        return TensioProblem.create(
            pn.load(self.network_path), lever_selection=self.lever_selection, lever_parameters=self.lever_parameters,
            simulation_parameters=self.simulation_parameters, loss_selection=self.loss_selection,
            loss_parameters=self.loss_parameters)


@dataclass(frozen=True)
class SavedSource:
    """A problem saved by ``TensioProblem.save`` (directory or zip), on a filesystem the actor can read."""

    path: str
    name: str | None = None  # default: the path

    @property
    def label(self) -> str:
        return self.name or self.path

    def load(self, actor: "TensioProblemRay") -> TensioProblem:
        return TensioProblem.load(path=self.path)


@dataclass(frozen=True)
class FeatureStoreSource:
    """A feature-store instance the actor downloads to its OWN node's disk, then loads: the multi-node path,
    no shared or driver filesystem assumed. *meta*: ``name`` / ``config_id`` / ``code_version`` /
    ``storage_path``; *feature_store_cfg*: the Hydra config of the client, built once per actor."""

    meta: dict
    feature_store_cfg: object

    @property
    def label(self) -> str:
        return str(self.meta.get("name"))

    def load(self, actor: "TensioProblemRay") -> TensioProblem:
        local_dir = tempfile.mkdtemp(prefix="tensio_instance_")
        try:
            # Load the path download_instance RETURNS: the file name comes from the server and need not equal
            # storage_path; unzip=False keeps the zip, which TensioProblem.load opens directly.
            local = actor.feature_store_client(self.feature_store_cfg).download_instance(
                name=self.meta["name"], config_id=self.meta["config_id"], code_version=self.meta["code_version"],
                output_dir=Path(local_dir), unzip=False)
            return TensioProblem.load(path=str(local))
        finally:
            shutil.rmtree(local_dir, ignore_errors=True)  # the loaded problem is fully in memory now


@dataclass(frozen=True)
class InitResult:
    """What an actor returns from :meth:`TensioProblemRay.initialize`: whether its source loaded, and why not."""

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

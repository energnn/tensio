# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Where an actor's problem comes from when it is an instance of a feature store
(:mod:`tensio.training.sources`)."""
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from energnn_feature_store_client import FeatureStoreClient

from ..problem import TensioProblem
from ..process import LeverParameters, LossParameters, SimulationParameters

#: What identifies an instance in a feature store: the keys of its metadata a download needs.
INSTANCE_KEYS = ("name", "config_id", "code_version")


@dataclass(frozen=True)
class FeatureStoreSource:
    """An instance of a feature store, which the actor downloads to its OWN node's disk, then loads: the
    multi-node path, no shared or driver filesystem assumed. *instance* is what identifies it
    (:data:`INSTANCE_KEYS`); the three sets of parameters are the run's, used in place of the saved ones
    (``None`` keeps the saved ones: :meth:`TensioProblem.load <tensio.problem.TensioProblem.load>`)."""

    instance: Mapping
    client: FeatureStoreClient
    lever_parameters: LeverParameters | None = None
    simulation_parameters: SimulationParameters | None = None
    loss_parameters: LossParameters | None = None

    @property
    def label(self) -> str:
        return str(self.instance["name"])

    def load(self) -> TensioProblem:
        local_dir = tempfile.mkdtemp(prefix="tensio_instance_")
        try:
            # Load the path download_instance RETURNS: the file name comes from the server and need not equal
            # the instance's storage path; unzip=False keeps the zip, which TensioProblem.load opens directly.
            local = self.client.download_instance(**self.instance, output_dir=Path(local_dir), unzip=False)
            return TensioProblem.load(path=str(local), lever_parameters=self.lever_parameters,
                                      simulation_parameters=self.simulation_parameters,
                                      loss_parameters=self.loss_parameters)
        finally:
            shutil.rmtree(local_dir, ignore_errors=True)  # the loaded problem is fully in memory now


def feature_store_sources(instances: Iterable[Mapping], client: FeatureStoreClient, *,
                          lever_parameters: LeverParameters | None = None,
                          simulation_parameters: SimulationParameters | None = None,
                          loss_parameters: LossParameters | None = None) -> list[FeatureStoreSource]:
    """One :class:`FeatureStoreSource` per instance (its metadata, of which :data:`INSTANCE_KEYS` are kept),
    all with the same client and the same parameters."""
    return [FeatureStoreSource({key: instance[key] for key in INSTANCE_KEYS}, client,
                               lever_parameters=lever_parameters, simulation_parameters=simulation_parameters,
                               loss_parameters=loss_parameters)
            for instance in instances]

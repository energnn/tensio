# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""A feature store in a local directory, for the tests: the two methods of
:class:`~energnn_feature_store_client.FeatureStoreClient` that tensio relies on, and a dataset of what it holds.
Like the real client, it only holds plain data, so it is sent to the Ray actors as it is."""
import datetime
import os
import shutil
from pathlib import Path

from energnn.graph import GraphShape, max_shape
from energnn_feature_store_client import ProblemDataset, ProblemMetadata


class LocalFeatureStoreClient:
    def __init__(self, root):
        self.root = str(root)

    def register_instance(self, instance) -> bool:
        """Read the metadata of *instance*, give it a storage path and save it there, as the real client does."""
        metadata = instance.get_metadata()
        metadata["storage_path"] = f"{metadata.name}.zip"
        instance.save(path=os.path.join(self.root, metadata["storage_path"]))
        return True

    def download_instance(self, name: str, config_id: str, code_version: int, output_dir: Path,
                          unzip: bool = True) -> Path:
        stored = os.path.join(self.root, f"{name}.zip")
        if not os.path.exists(stored):
            raise FileNotFoundError(f"Instance with name '{name}', config ID '{config_id}' and version {code_version} "
                            "does not exist.")
        return Path(shutil.copy(stored, output_dir))


def dataset_of(instances: list[ProblemMetadata]) -> ProblemDataset:
    """The dataset of *instances*, with the largest of their context and decision shapes, as a feature store
    declares them."""
    def largest(key: str) -> dict:
        return max_shape([GraphShape.from_jsonable_dict(instance[key]) for instance in instances]).to_jsonable_dict()

    return ProblemDataset(name="tests", split="train", version=1, instances=list(instances),
                          context_max_shape=largest("context_shape"), decision_max_shape=largest("decision_shape"),
                          generation_date=datetime.datetime(2026, 1, 1), selection_criteria={})

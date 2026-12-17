# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The problem that registers in a feature store."""
import inspect
from collections.abc import Mapping

import pypowsybl.network as pn
from energnn_feature_store_client import ProblemMetadata

from ..problem import TensioProblem
from ..problem_io import read_metadata, write_instance
from ..process import LeverParameters, LeverSelection, LossParameters, LossSelection, SimulationParameters


class FeatureStoreProblem(TensioProblem):
    """A :class:`~tensio.problem.TensioProblem` that registers in a feature store: it carries what the store
    knows an instance by (:meth:`get_metadata`), which
    :meth:`~energnn_feature_store_client.FeatureStoreClient.register_instance` reads before it saves the
    problem and uploads it::

        problem = FeatureStoreProblem(network, name="42", config_id=cfg.id, filter_tags={"region": "north"})
        client.register_instance(problem)

    :param network: The pypowsybl network.
    :param name: Unique name of the instance in a dataset.
    :param config_id: Identifier of the build configuration that generated this instance.
    :param filter_tags: Tags used to select this instance into datasets (e.g. date, region).

    The other parameters describe the three blocks of the problem, as for a
    :class:`~tensio.problem.TensioProblem`.
    """

    def __init__(self, network: pn.Network, *, name: str, config_id: str = "", filter_tags: dict | None = None,
                 lever_selection: LeverSelection | None = None,
                 lever_parameters: LeverParameters | None = None,
                 simulation_parameters: SimulationParameters | None = None,
                 loss_selection: LossSelection | None = None,
                 loss_parameters: LossParameters | None = None):
        super().__init__(network, lever_selection=lever_selection, lever_parameters=lever_parameters,
                         simulation_parameters=simulation_parameters, loss_selection=loss_selection,
                         loss_parameters=loss_parameters)
        #: What the feature store knows this instance by: its name, config and filter tags, the code version
        #: and the shapes of its context and decision.
        self.metadata: ProblemMetadata | None = ProblemMetadata(
            name=name,
            config_id=config_id,
            code_version=self.get_code_version(),
            context_shape=self.context.true_shape.to_jsonable_dict(),
            decision_shape=self.zero_decision.true_shape.to_jsonable_dict(),
            filter_tags=filter_tags or {},
        )

    def get_metadata(self) -> ProblemMetadata:
        """The :class:`~energnn_feature_store_client.ProblemMetadata` of this instance.

        :raises ValueError: If it has none: it was loaded from an instance saved without (:meth:`load`).
        """
        if self.metadata is None:
            raise ValueError("This problem has no feature store metadata: the instance it was loaded from was "
                             "saved by a TensioProblem, not by a FeatureStoreProblem.")
        return self.metadata

    def save(self, *, path: str, iidm_format: str = "BIIDM") -> None:
        """Write this instance at *path*, as :meth:`TensioProblem.save <tensio.problem.TensioProblem.save>`
        does, with its metadata as the ``problem_metadata`` of the instance's ``metadata.json``."""
        write_instance(path, process=self.process, context=self.context, problem_metadata=self.metadata,
                       iidm_format=iidm_format)

    @classmethod
    def load(cls, *, path: str, lever_parameters: LeverParameters | None = None,
             simulation_parameters: SimulationParameters | None = None,
             loss_parameters: LossParameters | None = None) -> "FeatureStoreProblem":
        """Load an instance written by :meth:`save`, as :meth:`TensioProblem.load
        <tensio.problem.TensioProblem.load>` does, with its metadata (``None`` when it was saved without)."""
        problem = super().load(path=path, lever_parameters=lever_parameters,
                               simulation_parameters=simulation_parameters, loss_parameters=loss_parameters)
        saved = read_metadata(path)["problem_metadata"]
        problem.metadata = None if saved is None else _problem_metadata(saved)
        return problem


def _problem_metadata(saved: Mapping) -> ProblemMetadata:
    """*saved* as a :class:`~energnn_feature_store_client.ProblemMetadata`, the keys its constructor does not
    take set after it."""
    known = inspect.signature(ProblemMetadata.__init__).parameters
    metadata = ProblemMetadata(**{key: value for key, value in saved.items() if key in known})
    metadata.update({key: value for key, value in saved.items() if key not in known})
    return metadata

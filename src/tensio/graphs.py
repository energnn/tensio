# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The graphs: the context and decision structures, the zero decision, and the ``get_context`` /
``get_zero_decision`` a problem and a batch of them share."""
import copy

import numpy as np
from energnn.graph import Graph, GraphStructure, HyperEdgeSet, HyperEdgeSetStructure
from energnn.trainer import get_graph_statistics

from .conversion import TENSIO_INPUT_CONVERTER
from .process import FAMILIES

TensioInputStructure: GraphStructure = TENSIO_INPUT_CONVERTER.get_structure()
TensioOutputStructure: GraphStructure = GraphStructure(hyper_edge_sets={
    f.key: HyperEdgeSetStructure(port_list=None, feature_list=[f.decision_feature]) for f in FAMILIES})


def context_structure() -> GraphStructure:
    """:data:`TensioInputStructure`, for a Hydra ``_target_`` (the model's structures in train.yaml)."""
    return TensioInputStructure


def decision_structure() -> GraphStructure:
    """:data:`TensioOutputStructure`, for a Hydra ``_target_``."""
    return TensioOutputStructure


class TensioStructures:
    """The context and decision graph structures every problem, batch and loader exposes."""

    @property
    def context_structure(self) -> GraphStructure:
        return TensioInputStructure

    @property
    def decision_structure(self) -> GraphStructure:
        return TensioOutputStructure


class TensioGraphs(TensioStructures):
    """``get_context`` / ``get_zero_decision`` for a problem and a batch of them (``context``,
    ``zero_decision``, ``context_metrics``): the graph, and on a metrics step its statistics over
    ``_statistics_axis`` (``None`` for one problem, 1, the members, for a batch)."""

    _statistics_axis: int | None = None
    #: Whether ``get_context`` returns the context's statistics on a metrics step. Off by default: the context
    #: does not change between steps, and the statistics cost a deep copy of it. A batch sets it from its loader.
    context_metrics: bool = False

    def _graph_out(self, graph: Graph) -> Graph:
        """The graph as handed to the caller."""
        return graph

    def get_context(self, step_with_metrics: bool = False, step: int | None = None) -> tuple[Graph, dict]:
        """``(context, metrics)``: its statistics on a metrics step if the problem was built to produce them.

        :param step: Training step (unused, kept for API compliance).
        """
        metrics = (get_graph_statistics(copy.deepcopy(self.context), axis=self._statistics_axis)
                   if self.context_metrics and step_with_metrics else {})
        return self._graph_out(self.context), metrics

    def get_zero_decision(self, step_with_metrics: bool = False, step: int | None = None) -> tuple[Graph, dict]:
        """``(zero_decision, metrics)``: its statistics on a metrics step.

        The decision is a copy: a descent updates it in place, which must not move the problem's own zero.

        :param step: Training step (unused, kept for API compliance).
        """
        metrics = (get_graph_statistics(copy.deepcopy(self.zero_decision), axis=self._statistics_axis)
                   if step_with_metrics else {})
        return self._graph_out(copy.deepcopy(self.zero_decision)), metrics


def build_zero_decision(context: Graph) -> Graph:
    """Build a zero-valued decision graph whose shape matches the context.

    Each controllable hyper-edge set in the decision is initialised with
    features set to 0, inferred from the corresponding hyper-edge set in
    *context*.

    :param context: Context graph returned by :meth:`TensioProcess.extract_context`.
    :returns: A decision :class:`~energnn.graph.Graph` with all features at 0.
    """
    hyper_edge_set_dict = {}
    for edge_name, edge_structure in TensioOutputStructure.hyper_edge_sets.items():
        n_obj = context.hyper_edge_sets[edge_name].n_obj
        feature_dict = {feat: np.zeros(n_obj, dtype=np.float32) for feat in edge_structure.feature_list}
        hyper_edge_set_dict[edge_name] = HyperEdgeSet.from_dict(port_dict=None, feature_dict=feature_dict)
    return Graph.from_dict(hyper_edge_set_dict=hyper_edge_set_dict, n_addresses=0)

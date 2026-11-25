# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""Padding graphs to a common shape so they collate into a batch, and splitting a batch back."""
import jax.numpy as jnp
from energnn.graph import Graph, GraphShape, separate_graphs


def normalize_shape(shape: GraphShape) -> GraphShape:
    """Squeeze 1-D shape arrays to 0-D scalars.

    pypowsybl_to_energnn produces GraphShape values as rank-1 arrays
    (e.g. ``Array([13])``), but energnn's ``pad`` expects rank-0 scalars
    (``Array(13)``).  This function normalises a shape so that subsequent
    padding calls do not raise ``TypeError``.
    """
    return GraphShape(
        hyper_edge_sets={k: jnp.squeeze(v) for k, v in shape["hyper_edge_sets"].items()},
        addresses=jnp.squeeze(shape["addresses"]),
    )


def pad_for_collation(graphs: list[Graph], max_shape: GraphShape) -> None:
    """Normalise each graph's ``current_shape`` and pad it to *max_shape* in-place."""
    for g in graphs:
        g.current_shape = normalize_shape(g.current_shape)
        g.pad(target_shape=max_shape)


def split(decision: Graph) -> list[Graph]:
    """A collated batch graph as its members' real-shaped graphs."""
    members = separate_graphs(decision)
    for g in members:
        g.unpad()
    return members

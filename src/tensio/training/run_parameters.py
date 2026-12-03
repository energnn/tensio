# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The loss weights and lever parameters a model was trained with, kept in each of its checkpoints.

A model's decision only means something with the lever parameters of its training run (a delta is turned
into a logit or a setpoint by them), and its scores with that run's loss weights. They are written in every
checkpoint, so that applying the model reads them from there instead of from a config that may have changed
since::

    checkpoint_manager = save_run_parameters(checkpoint_manager, loss=loss, levers=levers)   # training
    trainer.train(train_loader=TensioProblemLoader(..., loss=loss, levers=levers), checkpoint_manager=...)

    loss, levers = read_run_parameters(checkpoint_manager, step=step)                        # applying
    problem = TensioProblem.load(path=..., loss=loss, levers=levers)
"""
from collections.abc import Mapping

from ..process import Levers, Loss
from ..process.objective.loss import LOSS_KEY

#: The key of the run parameters in a checkpoint's custom metadata.
METADATA_KEY = "tensio"
_LEVERS_KEY = "levers"


def run_parameters(*, loss: Loss, levers: Levers) -> dict:
    """The weights of *loss* and the relaxation parameters of *levers* as plain data (JSON): ``{"loss":
    {weight: value}, "levers": {family key: {parameter: value}}}``, their selections left out."""
    return {LOSS_KEY: {name: float(getattr(loss, name)) for name in Loss.WEIGHTS},
            _LEVERS_KEY: {key: {name: float(value) for name, value in values.items()}
                          for key, values in levers.parameters().items()}}


def loss_and_levers(parameters: Mapping) -> tuple[Loss, Levers]:
    """The loss and the levers that carry *parameters* (:func:`run_parameters`), with the default selections:
    what :meth:`TensioProblem.load <tensio.problem.TensioProblem.load>` and the loader take."""
    return Loss(**parameters[LOSS_KEY]), Levers.from_config(parameters[_LEVERS_KEY])


def save_run_parameters(checkpoint_manager, *, loss: Loss, levers: Levers):
    """Make *checkpoint_manager* (an orbax ``CheckpointManager``) write the :func:`run_parameters` of *loss*
    and *levers* in the metadata of every checkpoint it saves from now on, and return it.

    They go in the checkpoint's own directory (orbax's ``custom_metadata``), which is what a remote
    checkpoint manager uploads. energnn's ``Trainer`` has no way to hand metadata to the checkpoints it
    saves, hence the manager's ``save`` being wrapped here.
    """
    parameters = run_parameters(loss=loss, levers=levers)
    save = checkpoint_manager.save

    def save_with_run_parameters(step, *args, custom_metadata=None, **kwargs):
        return save(step, *args, custom_metadata={**(custom_metadata or {}), METADATA_KEY: parameters}, **kwargs)

    checkpoint_manager.save = save_with_run_parameters
    return checkpoint_manager


def read_run_parameters(checkpoint_manager, *, step: int) -> tuple[Loss, Levers] | None:
    """The loss and levers (:func:`loss_and_levers`) of the run that saved the checkpoint *step* of
    *checkpoint_manager*, which must be on local disk; ``None`` for a checkpoint saved without them."""
    parameters = (checkpoint_manager.metadata(step).custom_metadata or {}).get(METADATA_KEY)
    return None if parameters is None else loss_and_levers(parameters)

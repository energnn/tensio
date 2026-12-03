# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The lever and loss parameters a model was trained with, kept in each of its checkpoints.

A model's decision only means something with the lever parameters of its training run (a delta is turned
into a logit or a setpoint by them), and its scores with that run's loss parameters. They are written in
every checkpoint, so that applying the model reads them from there instead of from a config that may have
changed since::

    checkpoint_manager = save_run_parameters(checkpoint_manager, lever_parameters=lever_parameters,
                                             loss_parameters=loss_parameters)                # training
    trainer.train(train_loader=TensioProblemLoader(..., lever_parameters=lever_parameters,
                                                   loss_parameters=loss_parameters), checkpoint_manager=...)

    lever_parameters, loss_parameters = read_run_parameters(checkpoint_manager, step=step)   # applying
    problem = TensioProblem.load(path=..., lever_parameters=lever_parameters, loss_parameters=loss_parameters)
"""
from collections.abc import Mapping
from dataclasses import asdict

from ..process import LeverParameters, LossParameters

#: The key of the run parameters in a checkpoint's custom metadata, and of each block's parameters in them.
METADATA_KEY = "tensio"
LEVERS_KEY = "levers"
LOSS_KEY = "loss"


def run_parameters(*, lever_parameters: LeverParameters, loss_parameters: LossParameters) -> dict:
    """*lever_parameters* and *loss_parameters* as plain data (JSON): ``{"levers": {family name: {parameter:
    value}}, "loss": {parameter: value}}``."""
    return {LEVERS_KEY: asdict(lever_parameters), LOSS_KEY: asdict(loss_parameters)}


def parameters_from(parameters: Mapping) -> tuple[LeverParameters, LossParameters]:
    """The lever and loss parameters that :func:`run_parameters` wrote as plain data: what
    :meth:`TensioProblem.load <tensio.problem.TensioProblem.load>` and the loader take.

    :raises ValueError: If *parameters* were written before the levers were described by family name.
    """
    levers = parameters[LEVERS_KEY]
    if any(key.startswith("controllable_") for key in levers):
        raise ValueError(f"These run parameters were written by an earlier version (lever sections {sorted(levers)}): "
                         "give the run's LeverParameters and LossParameters explicitly instead.")
    return LeverParameters(**levers), LossParameters(**parameters[LOSS_KEY])


def save_run_parameters(checkpoint_manager, *, lever_parameters: LeverParameters, loss_parameters: LossParameters):
    """Make *checkpoint_manager* (an orbax ``CheckpointManager``) write the :func:`run_parameters` of
    *lever_parameters* and *loss_parameters* in the metadata of every checkpoint it saves from now on, and
    return it.

    They go in the checkpoint's own directory (orbax's ``custom_metadata``), which is what a remote
    checkpoint manager uploads. energnn's ``Trainer`` has no way to hand metadata to the checkpoints it
    saves, hence the manager's ``save`` being wrapped here.
    """
    parameters = run_parameters(lever_parameters=lever_parameters, loss_parameters=loss_parameters)
    save = checkpoint_manager.save

    def save_with_run_parameters(step, *args, custom_metadata=None, **kwargs):
        return save(step, *args, custom_metadata={**(custom_metadata or {}), METADATA_KEY: parameters}, **kwargs)

    checkpoint_manager.save = save_with_run_parameters
    return checkpoint_manager


def read_run_parameters(checkpoint_manager, *, step: int) -> tuple[LeverParameters, LossParameters] | None:
    """The lever and loss parameters (:func:`parameters_from`) of the run that saved the checkpoint *step* of
    *checkpoint_manager*, which must be on local disk; ``None`` for a checkpoint saved without them."""
    parameters = (checkpoint_manager.metadata(step).custom_metadata or {}).get(METADATA_KEY)
    return None if parameters is None else parameters_from(parameters)

# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The run's loss weights and lever parameters in a checkpoint (:mod:`tensio.training.run_parameters`)."""
import json

import numpy as np
import orbax.checkpoint as ocp
import pytest

from tensio.process import Levers, Loss
from tensio.training.run_parameters import (
    loss_and_levers,
    read_run_parameters,
    run_parameters,
    save_run_parameters,
)


def _run():
    return (Loss(lambda_j=0.5, epsilon_v=0.1, countries=["FR"]),
            Levers(controllable_shunts=["s1"], shunts_beta=2.0, shunts_max_logit=float("inf"),
                   delta_generators_factor=0.02))


def test_run_parameters_round_trip() -> None:
    """Every weight and parameter survives as plain JSON data; the selections are left out."""
    loss, levers = _run()
    parameters = json.loads(json.dumps(run_parameters(loss=loss, levers=levers)))
    assert set(parameters["loss"]) == set(Loss.WEIGHTS)
    restored_loss, restored_levers = loss_and_levers(parameters)
    assert {name: getattr(restored_loss, name) for name in Loss.WEIGHTS} == \
           {name: getattr(loss, name) for name in Loss.WEIGHTS}
    assert restored_levers.parameters() == levers.parameters()
    assert restored_levers.parameters()["controllable_shunts"]["max_logit"] == float("inf")
    assert restored_loss.selection["countries"] is None and restored_levers.controllable_shunts is True


def test_checkpoints_carry_run_parameters(tmp_path) -> None:
    """Every checkpoint saved as energnn's Trainer does carries the run parameters in its own directory,
    still restores, and a manager opened later on that directory reads them back."""
    loss, levers = _run()
    data = {"model": {"w": np.arange(3.0)}, "step": 7, "score": 1.5}
    manager = save_run_parameters(ocp.CheckpointManager(tmp_path / "run"), loss=loss, levers=levers)
    manager.save(7, args=ocp.args.StandardSave(data))
    manager.wait_until_finished()
    assert "tensio" in json.loads((tmp_path / "run" / "7" / "_CHECKPOINT_METADATA").read_text())["custom_metadata"]

    later = ocp.CheckpointManager(tmp_path / "run")
    np.testing.assert_array_equal(later.restore(7, args=ocp.args.StandardRestore(data))["model"]["w"], np.arange(3.0))
    restored_loss, restored_levers = read_run_parameters(later, step=7)
    assert restored_loss.lambda_j == pytest.approx(0.5)
    assert restored_levers.parameters() == levers.parameters()


def test_checkpoint_without_run_parameters(tmp_path) -> None:
    manager = ocp.CheckpointManager(tmp_path / "run")
    manager.save(1, args=ocp.args.StandardSave({"w": np.zeros(2)}))
    manager.wait_until_finished()
    assert read_run_parameters(manager, step=1) is None

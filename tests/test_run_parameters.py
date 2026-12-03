# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""The run's lever and loss parameters in a checkpoint (:mod:`tensio.training.run_parameters`)."""
import json

import numpy as np
import orbax.checkpoint as ocp
import pytest

from tensio.process import LeverParameters, LossParameters
from tensio.training.run_parameters import (
    parameters_from,
    read_run_parameters,
    run_parameters,
    save_run_parameters,
)


def _run():
    return (LeverParameters(shunts={"beta": 2.0, "max_logit": float("inf")}, generators={"delta_factor": 0.02}),
            LossParameters(lambda_j=0.5, epsilon_v=0.1))


def test_run_parameters_round_trip() -> None:
    """Every parameter survives as plain JSON data, under the name of its block and of its family."""
    lever_parameters, loss_parameters = _run()
    parameters = json.loads(json.dumps(run_parameters(lever_parameters=lever_parameters,
                                                      loss_parameters=loss_parameters)))
    assert set(parameters) == {"levers", "loss"}
    assert set(parameters["levers"]) == {"shunts", "lines", "zones", "generators"}
    assert parameters["levers"]["shunts"]["max_logit"] == float("inf")
    assert parameters_from(parameters) == (lever_parameters, loss_parameters)


def test_run_parameters_of_an_earlier_version_are_refused() -> None:
    """The lever sections used to be named by family key, with other parameter names: a clear error."""
    with pytest.raises(ValueError, match="earlier version"):
        parameters_from({"loss": {"lambda_j": 0.5}, "levers": {"controllable_shunts": {"init_shunt_factor": 1.0}}})


def test_checkpoints_carry_run_parameters(tmp_path) -> None:
    """Every checkpoint saved as energnn's Trainer does carries the run parameters in its own directory,
    still restores, and a manager opened later on that directory reads them back."""
    lever_parameters, loss_parameters = _run()
    data = {"model": {"w": np.arange(3.0)}, "step": 7, "score": 1.5}
    manager = save_run_parameters(ocp.CheckpointManager(tmp_path / "run"), lever_parameters=lever_parameters,
                                  loss_parameters=loss_parameters)
    manager.save(7, args=ocp.args.StandardSave(data))
    manager.wait_until_finished()
    assert "tensio" in json.loads((tmp_path / "run" / "7" / "_CHECKPOINT_METADATA").read_text())["custom_metadata"]

    later = ocp.CheckpointManager(tmp_path / "run")
    np.testing.assert_array_equal(later.restore(7, args=ocp.args.StandardRestore(data))["model"]["w"], np.arange(3.0))
    assert read_run_parameters(later, step=7) == (lever_parameters, loss_parameters)


def test_checkpoint_without_run_parameters(tmp_path) -> None:
    manager = ocp.CheckpointManager(tmp_path / "run")
    manager.save(1, args=ocp.args.StandardSave({"w": np.zeros(2)}))
    manager.wait_until_finished()
    assert read_run_parameters(manager, step=1) is None

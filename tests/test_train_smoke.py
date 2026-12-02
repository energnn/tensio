# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tier-1 end-to-end training smoke tests.

Drives the REAL energnn training loop — GNN forward -> physics-VJP backward -> optax update — over
batches that are *loaded from serialised instances* (TensioProblem.save -> TensioProblemBatch.create ->
SavedSource -> load), using the actual trainer AND the actual ``problem`` block from
tests/data/train_config/train.yaml. The problem is built with ``cfg.problem`` (so the monitored-bus selection,
``min_nominal_v=200``, and the fictitious thresholds are the real ones) and each actor then gets
``apply_run_config`` with that same block — exactly what TensioProblemLoader does at train time, so the run-time
scalars (relaxation factors, ``beta``/``max_logit``, the objective
weights) match a real run. No feature store, tracker or checkpoint manager is needed: the Trainer treats
those as optional.

Slow (builds IEEE-300, runs a few GNN forward/backward passes with load flows) — ~1-3 min each.
"""
import os

import hydra
import jax
import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
import ray
from energnn.graph import max_shape
from flax import nnx
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tensio.problem import TensioProblem
from tensio.process.objective.levers.preparation import SHUNTS_ID_COLUMN
from tensio.training.actor import TensioProblemRay
from tensio.training.batch import TensioProblemBatch
from tensio.training.collation import normalize_shape
from tensio.training.sources import SavedSource

instantiate = hydra._internal.instantiate._instantiate2.instantiate

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_TESTS_DIR, "data")
_TRAIN_CONFIG_DIR = os.path.join(_DATA, "train_config")
_IEEE118 = (
    os.path.join(_DATA, "networks", "ieee118.xiidm"),
    os.path.join(_DATA, "config", "controllable_lines.csv"),
    os.path.join(_DATA, "config", "controllable_shunts.csv"),
    os.path.join(_DATA, "config", "secondary_voltage_control_zones.csv"),
)
_IEEE300_CFG_DIR = os.path.join(_DATA, "config", "ieee300")


def _train_cfg():
    """Compose the real training config (trainer + problem block) once."""
    with initialize_config_dir(version_base=None, config_dir=_TRAIN_CONFIG_DIR):
        return compose(config_name="train")


def _ieee300_tensio_network(path: str) -> str:
    """Write a load-flow-suitable IEEE-300 (FR-tagged, tap regulation off) to *path*; return it."""
    n = pn.create_ieee300()
    subs = n.get_substations()
    n.update_substations(pd.DataFrame({"country": ["FR"] * len(subs)}, index=subs.index))
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again
    # (1.17.0 per-unit regression): reading all columns throws on IEEE-300.
    rtc = n.get_ratio_tap_changers(attributes=["regulating"])
    if len(rtc):
        n.update_ratio_tap_changers(pd.DataFrame({"regulating": [False] * len(rtc)}, index=rtc.index))
    n.save(path, format="XIIDM")
    return path


def _violated_ieee300_network(path: str, band: float = 0.05) -> tuple[str, int]:
    """Write a SHUNT-SOLVABLE violated IEEE-300 and return ``(path, n_deactivated_caps)``.

    IEEE-300 ships with no voltage limits (=> zero violations => a pure-losses objective, nothing to fix),
    so we manufacture violations the levers can act on: set +-*band* voltage limits AND deactivate the
    capacitive controllable shunts (``section_count=0``). That drives monitored buses undervoltage — a
    violation the model fixes by ACTIVATING those shunts. See memory ``prep-shunt-section-count``.
    """
    n = _make_base_ieee300()
    vl = n.get_voltage_levels()
    n.update_voltage_levels(pd.DataFrame(
        {"low_voltage_limit": (1 - band) * vl["nominal_v"].to_numpy(),
         "high_voltage_limit": (1 + band) * vl["nominal_v"].to_numpy()}, index=vl.index))
    shunt_ids = pd.read_csv(os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"))[SHUNTS_ID_COLUMN].tolist()
    sh = n.get_shunt_compensators()
    caps = [i for i in shunt_ids if i in sh.index and sh.loc[i, "b"] > 0]  # capacitive controllable shunts
    n.update_shunt_compensators(pd.DataFrame({"section_count": [0] * len(caps)}, index=caps))  # deactivate
    n.save(path, format="XIIDM")
    return path, len(caps)


def _make_base_ieee300() -> pn.Network:
    n = pn.create_ieee300()
    subs = n.get_substations()
    n.update_substations(pd.DataFrame({"country": ["FR"] * len(subs)}, index=subs.index))
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again
    # (1.17.0 per-unit regression): reading all columns throws on IEEE-300.
    rtc = n.get_ratio_tap_changers(attributes=["regulating"])
    if len(rtc):
        n.update_ratio_tap_changers(pd.DataFrame({"regulating": [False] * len(rtc)}, index=rtc.index))
    return n


def _param_vector(model) -> np.ndarray:
    """Flatten every trainable parameter of *model* into one vector for a before/after comparison."""
    leaves = jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))
    return np.concatenate([np.asarray(leaf).ravel() for leaf in leaves])


def _build_batch(envs, pb_list, tmp_path, run_cfg):
    """Serialise *pb_list*, build a collated batch over *envs*, and re-apply *run_cfg* to each actor
    (mirrors TensioProblemLoader: build-time cfg + train-time apply_run_config)."""
    paths = []
    for i, pb in enumerate(pb_list):
        p = str(tmp_path / f"member_{i}")
        pb.save(path=p)
        paths.append(p)
    context_max_shape = normalize_shape(max_shape([pb.get_context()[0].true_shape for pb in pb_list]))
    decision_max_shape = normalize_shape(
        max_shape([pb.get_zero_decision()[0].true_shape for pb in pb_list])
    )
    batch = TensioProblemBatch.create(
        envs, [SavedSource(p) for p in paths],
        context_max_shape=context_max_shape, zero_decision_max_shape=decision_max_shape,
    )
    batch.apply_run_config(run_cfg)
    return batch


@pytest.mark.timeout(600)
def test_training_runs_end_to_end(tmp_path):
    """Machinery: the training loop runs, scores finitely on a heterogeneous [118, 300] batch, and the
    gradient moves the model (forward -> physics-VJP backward -> optax update flowed end to end). Eval off."""
    cfg = _train_cfg()
    problem_cfg = cfg.problem
    run_cfg = OmegaConf.to_container(problem_cfg, resolve=True)

    net_118, lines_118, shunts_118, secondary_voltage_control_118 = _IEEE118
    pb_118 = TensioProblem.create_from_path(
        network_path=net_118, lines_path=lines_118, shunts_path=shunts_118,
        secondary_voltage_control_path=secondary_voltage_control_118, cfg=problem_cfg
    )
    net_300 = _ieee300_tensio_network(str(tmp_path / "ieee300_fr.xiidm"))
    pb_300 = TensioProblem.create_from_path(
        network_path=net_300,
        lines_path=os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
        shunts_path=os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
        secondary_voltage_control_path=os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv"),
        cfg=problem_cfg,
    )

    trainer = instantiate(cfg.trainer)

    ray.init(num_cpus=2, log_to_driver=False, ignore_reinit_error=True)
    try:
        envs = [TensioProblemRay.remote() for _ in range(2)]
        batch = _build_batch(envs, [pb_118, pb_300], tmp_path, run_cfg)
        loader = [batch]
        context = batch.get_context()[0]

        def eager_scores() -> np.ndarray:
            decision, _ = trainer.model.forward_batch(graph=context)
            scores, _ = batch.get_score(decision=decision)
            return np.asarray(scores)

        scores_before = eager_scores()
        params_before = _param_vector(trainer.model)

        # Eval off here — this test scopes to "does the training machinery run"; the eval-on path is
        # covered by test_eval_on_heterogeneous_batch and test_eval_on_violated_ieee300 below.
        trainer.train(
            train_loader=loader, val_loader=None, checkpoint_manager=None, n_epochs=2,
            tracker=None, log_period=None, eval_period=None, eval_before_training=False,
            eval_after_epoch=False, progress_bar=False, optim_mode="minimize",
        )

        params_after = _param_vector(trainer.model)
        scores_after = eager_scores()
    finally:
        ray.shutdown()

    assert scores_before.shape == (2,) and np.all(np.isfinite(scores_before)), scores_before
    assert np.all(np.isfinite(scores_after)), scores_after
    assert params_before.shape == params_after.shape
    assert np.linalg.norm(params_after - params_before) > 0.0, "model parameters did not change"


@pytest.mark.timeout(600)
def test_eval_on_heterogeneous_batch(tmp_path):
    """Regression guard: the REAL eval path (step_with_metrics=True through _jit_eval_forward + get_score) must run
    and score FINITELY on a heterogeneous (padded) [118, 300] batch.

    This used to NaN: energnn's Graph.get_graph_statistics masked fictitious rows to NaN *in place*, poisoning the
    context graph fed to the GNN (message passing spreads NaN to every node), so the decision NaN'd and
    pypowsybl rejected the secondary voltage control pilot-point target — the server failure. Fixed by making get_statistics
    side-effect-free (it restores the original feature arrays before returning). If this test regresses to
    NaN, that fix is missing from the installed energnn.
    """
    cfg = _train_cfg()
    problem_cfg = cfg.problem
    run_cfg = OmegaConf.to_container(problem_cfg, resolve=True)

    net_118, lines_118, shunts_118, secondary_voltage_control_118 = _IEEE118
    pb_118 = TensioProblem.create_from_path(
        network_path=net_118, lines_path=lines_118, shunts_path=shunts_118,
        secondary_voltage_control_path=secondary_voltage_control_118, cfg=problem_cfg
    )
    net_300 = _ieee300_tensio_network(str(tmp_path / "ieee300_fr.xiidm"))
    pb_300 = TensioProblem.create_from_path(
        network_path=net_300,
        lines_path=os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
        shunts_path=os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
        secondary_voltage_control_path=os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv"),
        cfg=problem_cfg,
    )

    trainer = instantiate(cfg.trainer)

    ray.init(num_cpus=2, log_to_driver=False, ignore_reinit_error=True)
    try:
        envs = [TensioProblemRay.remote() for _ in range(2)]
        batch = _build_batch(envs, [pb_118, pb_300], tmp_path, run_cfg)
        eval_score, _ = trainer.eval([batch])
    finally:
        ray.shutdown()

    assert np.isfinite(eval_score), eval_score


@pytest.mark.timeout(600)
def test_eval_on_violated_ieee300(tmp_path):
    """Eval-on training against a shunt-solvable violated IEEE-300, with the real config.

    Now that get_graph_statistics is side-effect-free we can force eval INSIDE the loop (eval_before_training +
    eval_after_epoch) on a network that actually has fixable violations. Asserts: (a) the instance is
    genuinely violated (monitored buses undervoltage at the zero decision — else there is nothing to learn),
    (b) the in-loop eval path stays finite across epochs, (c) the gradient moves the model. Whether the
    eval score *improves* over so few epochs on a single instance is reported (see the printed line) but not
    asserted — that convergence question is left to dedicated experiments.
    """
    cfg = _train_cfg()
    problem_cfg = cfg.problem
    run_cfg = OmegaConf.to_container(problem_cfg, resolve=True)

    net, n_caps = _violated_ieee300_network(str(tmp_path / "ieee300_violated.xiidm"))
    assert n_caps > 0, "no capacitive controllable shunts available to deactivate"
    pb = TensioProblem.create_from_path(
        network_path=net,
        lines_path=os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
        shunts_path=os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
        secondary_voltage_control_path=os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv"),
        cfg=problem_cfg,
    )

    trainer = instantiate(cfg.trainer)

    ray.init(num_cpus=1, log_to_driver=False, ignore_reinit_error=True)
    try:
        envs = [TensioProblemRay.remote()]
        batch = _build_batch(envs, [pb], tmp_path, run_cfg)
        loader = [batch]

        # Solvability precondition: the base case must have monitored undervoltage, else nothing to fix.
        zero, _ = batch.get_zero_decision()
        base_score, base_info = batch.get_score(decision=zero, step_with_metrics=True)
        n_low = base_info.get("compute_score/other/n_bus_v_low", [0])
        n_low = int(np.nan_to_num(np.asarray(n_low, dtype=float)).sum())

        eval_before, _ = trainer.eval([batch])
        params_before = _param_vector(trainer.model)
        trainer.train(
            train_loader=loader, val_loader=loader, checkpoint_manager=None, n_epochs=2,
            tracker=None, log_period=None, eval_period=1, eval_before_training=True,
            eval_after_epoch=True, progress_bar=False, optim_mode="minimize",
        )
        params_after = _param_vector(trainer.model)
        eval_after, _ = trainer.eval([batch])
    finally:
        ray.shutdown()

    print(f"\nviolated ieee300: {n_caps} caps deactivated, base n_bus_v_low={n_low}, "
          f"base_score={base_score[0]:.5f} | eval {eval_before:.5f} -> {eval_after:.5f} "
          f"(delta {eval_after - eval_before:+.5f})")

    assert n_low > 0, f"violated ieee300 has no monitored undervoltage (n_bus_v_low={n_low}) — not solvable"
    assert np.isfinite(base_score[0]), base_score
    assert np.isfinite(eval_before) and np.isfinite(eval_after), (eval_before, eval_after)
    assert np.linalg.norm(params_after - params_before) > 0.0, "model parameters did not change"

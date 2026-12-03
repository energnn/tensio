# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

from tensio.process import (
    ControllableGenerators,
    ControllableLines,
    ControllableSecondaryVoltageControlZones,
    ControllableShunts,
    TensioProcess,
)
from tests.from_files import process_from_files

_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "loss": {"min_nominal_v": 200.0, "epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    }
)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")


@pytest.fixture(scope="module")
def process():
    return process_from_files(
        network_path=_NETWORK_PATH,
        lines_path=_LINES_PATH,
        shunts_path=_SHUNTS_PATH,
        secondary_voltage_control_path=_SECONDARY_VOLTAGE_CONTROL_PATH,
        cfg=_CFG,
    )


def _apply_gradient(decision: SimpleNamespace, grad: SimpleNamespace, learning_rate: float) -> None:
    """Gradient descent update: decision -= lr * grad for all hyper edge sets."""
    for key in decision.hyper_edge_sets:
        g = np.array(grad.hyper_edge_sets[key].feature_array).reshape(-1, 1)
        decision.hyper_edge_sets[key].feature_array -= learning_rate * g


def _make_zero_decision(process: TensioProcess) -> SimpleNamespace:
    """Decision with all deltas at zero — leaves network state unchanged."""
    return SimpleNamespace(
        hyper_edge_sets={
            "controllable_shunts": SimpleNamespace(feature_array=np.zeros((len(process.controllable_shunts.df), 1))),
            "controllable_lines": SimpleNamespace(feature_array=np.zeros((len(process.controllable_lines.df), 1))),
            "controllable_secondary_voltage_control_zones": SimpleNamespace(
                feature_array=np.zeros((len(process.controllable_secondary_voltage_control_zones.df), 1))
            ),
            "controllable_generators": SimpleNamespace(
                feature_array=np.zeros((len(process.controllable_generators.df), 1))
            ),
        }
    )


class TestBuildFromFiles:
    def test_network_not_none(self, process):
        assert process.network is not None

    def test_controllable_shunts_is_nonempty(self, process):
        assert isinstance(process.controllable_shunts, ControllableShunts)
        assert not process.controllable_shunts.df.empty

    def test_controllable_lines_is_nonempty(self, process):
        assert isinstance(process.controllable_lines, ControllableLines)
        assert not process.controllable_lines.df.empty

    def test_controllable_secondary_voltage_control_zones_is_nonempty(self, process):
        assert isinstance(process.controllable_secondary_voltage_control_zones, ControllableSecondaryVoltageControlZones)
        assert not process.controllable_secondary_voltage_control_zones.df.empty

    def test_lines_to_optimize_has_thermal_limits(self, process):
        df = process.loss.lines_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"permanent_limit_1", "permanent_limit_2"}.issubset(df.columns)

    def test_twt_to_optimize_has_thermal_limits(self, process):
        df = process.loss.twt_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"permanent_limit_1", "permanent_limit_2"}.issubset(df.columns)

    def test_bus_to_optimize_has_voltage_limits(self, process):
        df = process.loss.bus_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"high_voltage_limit", "low_voltage_limit"}.issubset(df.columns)

    def test_cfg_parameters_are_stored(self, process):
        obj = process.loss
        cfg = _CFG.loss
        assert obj.epsilon_i == pytest.approx(cfg.epsilon_i)
        assert obj.epsilon_v == pytest.approx(cfg.epsilon_v)
        assert obj.lambda_i == pytest.approx(cfg.lambda_i)
        assert obj.lambda_v == pytest.approx(cfg.lambda_v)
        assert obj.lambda_j == pytest.approx(cfg.lambda_j)

    def test_lever_metric_values_reuse_family_conversions(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_shunts"].feature_array += 2.0
        decision.hyper_edge_sets["controllable_lines"].feature_array -= 1.0
        decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array += 10.0

        values = process.lever_metric_values(decision)

        np.testing.assert_allclose(
            values["controllable_shunts"]["value"],
            process.controllable_shunts.activation_logit(decision.hyper_edge_sets["controllable_shunts"]),
        )
        np.testing.assert_array_equal(
            values["controllable_shunts"]["baseline_active"],
            process.controllable_shunts.baseline_activation(),
        )
        np.testing.assert_allclose(
            values["controllable_lines"]["value"],
            process.controllable_lines.activation_logit(decision.hyper_edge_sets["controllable_lines"]),
        )
        np.testing.assert_array_equal(
            values["controllable_lines"]["baseline_active"],
            process.controllable_lines.baseline_activation(),
        )
        np.testing.assert_allclose(
            values["controllable_secondary_voltage_control_zones"]["features"]["setpoint_v"],
            process.controllable_secondary_voltage_control_zones.target_v(
                decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"]
            ),
        )
        np.testing.assert_allclose(
            values["controllable_secondary_voltage_control_zones"]["features"]["delta_v"],
            process.controllable_secondary_voltage_control_zones.activation_logit(
                decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"]
            ),
        )
        np.testing.assert_allclose(
            values["controllable_secondary_voltage_control_zones"]["nominal_v"],
            process.controllable_secondary_voltage_control_zones.pilot_nominal_v,
        )


class TestExtractContext:
    def test_returns_jax_graph(self, process):
        Graph = pytest.importorskip("energnn.graph", reason="energnn non disponible").Graph
        assert isinstance(process.extract_context(), Graph)

    def test_has_controllable_hyper_edge_sets(self, process):
        pytest.importorskip("energnn.graph", reason="energnn non disponible")
        ctx = process.extract_context()
        for key in (
            "controllable_shunts",
            "controllable_lines",
            "controllable_secondary_voltage_control_zones",
            "controllable_generators",
        ):
            assert key in ctx.hyper_edge_sets, f"hyper_edge_set manquant : {key}"


class TestGetScore:
    def test_returns_float_and_dict(self, process):
        score, infos = process.get_score(decision=_make_zero_decision(process))
        assert isinstance(score, float)
        assert isinstance(infos, dict)

    def test_score_is_non_negative(self, process):
        score, _ = process.get_score(decision=_make_zero_decision(process))
        assert score >= 0.0

    def test_without_info_compute_score_has_load_flow_status(self, process):
        # The light (step_with_metrics=False) path still surfaces LF status so callers can
        # detect/reject a diverged step and inspect Newton-Raphson iterations.
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=False)
        assert set(infos["compute_score"].keys()) == {"converged", "n_lf_iterations"}

    def test_with_info_has_expected_keys(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        expected_keys = {
            "converged",
            "line_overflow_score",
            "twt_overflow_score",
            "bus_voltage_score",
            "line_joule_score",
            "twt_joule_score",
            "score",
            "n_lf_iterations",
        }
        assert expected_keys.issubset(infos["compute_score"].keys())

    def test_with_info_score_matches_returned_score(self, process):
        score, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        assert infos["compute_score"]["score"] == pytest.approx(score)

    def test_with_info_individual_terms_are_non_negative(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        for key in (
            "line_overflow_score",
            "twt_overflow_score",
            "bus_voltage_score",
            "line_joule_score",
            "twt_joule_score",
        ):
            assert infos["compute_score"][key] >= 0.0, f"{key} must be non-negative"

    def test_with_info_has_delta_keys(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        expected_delta_keys = {
            "delta_score",
            "delta_line_overflow_score",
            "delta_twt_overflow_score",
            "delta_bus_voltage_score",
            "delta_line_joule_score",
            "delta_twt_joule_score",
        }
        assert expected_delta_keys.issubset(infos["compute_score"].keys())

    def test_with_info_has_monitoring_metrics(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        expected_monitoring_keys = {
            "n_line_violations",
            "max_line_overflow_pu",
            "n_twt_violations",
            "max_twt_overflow_pu",
            "n_bus_v_high",
            "n_bus_v_low",
            "max_v_overrange_kv",
            "max_v_underrange_kv",
            "total_losses_mw",
        }
        assert expected_monitoring_keys.issubset(infos["compute_score"]["other"].keys())

    def test_with_info_has_delta_monitoring_metrics(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        expected_delta_monitoring_keys = {
            "delta_n_line_violations",
            "delta_max_line_overflow_pu",
            "delta_n_twt_violations",
            "delta_max_twt_overflow_pu",
            "delta_n_bus_v_high",
            "delta_n_bus_v_low",
            "delta_max_v_overrange_kv",
            "delta_max_v_underrange_kv",
            "delta_total_losses_mw",
        }
        assert expected_delta_monitoring_keys.issubset(infos["compute_score"].keys())

    def test_zero_decision_delta_score_is_zero(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        assert infos["compute_score"]["delta_score"] == pytest.approx(0.0, abs=1e-6)

    def test_count_violations_matches_the_monitoring_metrics(self, process):
        """The score info carries no violation list; count_violations reads the solved state and agrees
        with the ``other`` counts of the same load flow."""
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        other = infos["compute_score"]["other"]
        assert "violations" not in infos["compute_score"]
        assert process.count_violations() == (other["n_line_violations"] + other["n_twt_violations"]
                                              + other["n_bus_v_high"] + other["n_bus_v_low"])

    def test_monitoring_metrics_are_non_negative(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), step_with_metrics=True)
        for key, val in infos["compute_score"]["other"].items():
            assert val >= 0.0, f"{key} must be non-negative"


class TestControllableShunts:
    def test_action_injection(self, process):
        decision = _make_zero_decision(process)
        score_1, _ = process.get_score(decision=decision)
        decision.hyper_edge_sets["controllable_shunts"].feature_array -= 10.0
        score_2, _ = process.get_score(decision=decision)
        assert score_2 != score_1

    def test_large_positive_delta_activates_all_shunts(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_shunts"].feature_array += 100.0
        process.get_score(decision=decision)
        network_counts = process.network.get_shunt_compensators().loc[process.controllable_shunts.df.index, "section_count"]
        assert (network_counts == 1).all()

    def test_large_negative_delta_deactivates_all_shunts(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_shunts"].feature_array -= 100.0
        process.get_score(decision=decision)
        network_counts = process.network.get_shunt_compensators().loc[process.controllable_shunts.df.index, "section_count"]
        assert (network_counts == 0).all()

    def test_unitary_injection_toggles_exactly_one_shunt(self, process):
        section_counts = process.controllable_shunts.df["section_count"]
        baseline_binary = (section_counts > 0).astype(int)
        decision = _make_zero_decision(process)

        for i in range(len(process.controllable_shunts.df)):
            decision.hyper_edge_sets["controllable_shunts"].feature_array *= 0
            delta = +10.0 if section_counts.iloc[i] == 0 else -10.0
            decision.hyper_edge_sets["controllable_shunts"].feature_array[i] = delta
            process.get_score(decision=decision)
            network_counts = process.network.get_shunt_compensators().loc[
                process.controllable_shunts.df.index, "section_count"
            ]
            toggled = network_counts != baseline_binary
            assert toggled.sum() == 1, f"Expected 1 shunt to toggle, got {toggled.sum()} (shunt index {i})"
            assert toggled.index[toggled][0] == process.controllable_shunts.df.index[i]

    def test_simulation_converges_for_all_unitary_shunt_actions(self, process):
        section_counts = process.controllable_shunts.df["section_count"]
        decision = _make_zero_decision(process)

        for i in range(len(process.controllable_shunts.df)):
            decision.hyper_edge_sets["controllable_shunts"].feature_array *= 0
            delta = +10.0 if section_counts.iloc[i] == 0 else -10.0
            decision.hyper_edge_sets["controllable_shunts"].feature_array[i] = delta
            _, infos = process.get_score(decision=decision, step_with_metrics=True)
            assert infos["compute_score"]["converged"], f"Simulation did not converge for shunt index {i}"

    def test_unitary_action_injection(self, process):
        """Test that toggling each shunt individually produces a distinct generator reactive power profile.

        Bus voltages are stabilized by secondary voltage control (SVC), so they cannot distinguish
        shunt actions. Generator Q dispatch is the observable that reflects each shunt's contribution.
        """
        section_counts = process.controllable_shunts.df["section_count"]
        gen_q_states = []
        decision = _make_zero_decision(process)

        for i in range(len(process.controllable_shunts.df)):
            decision.hyper_edge_sets["controllable_shunts"].feature_array *= 0
            delta = +10.0 if section_counts.iloc[i] == 0 else -10.0
            decision.hyper_edge_sets["controllable_shunts"].feature_array[i] = delta
            process.get_score(decision=decision)
            q = process.network.get_generators(attributes=["q"])["q"].to_numpy().copy()
            gen_q_states.append(q)

        for i in range(len(gen_q_states)):
            for j in range(i + 1, len(gen_q_states)):
                assert not np.allclose(gen_q_states[i], gen_q_states[j]), (
                    f"Shunts {i} and {j} produced identical generator Q profiles"
                )


class TestControllableLines:
    """Tests for line injection via _inject_decision.

    The line injection formula is: binary = (logit > 0) with logit = init_lines_factor + delta * delta_lines_factor.
    With init_lines_factor=1.0 and delta_lines_factor=1.0: logit = 1.0 + delta.
    A line disconnects when logit <= 0, i.e. delta <= -1.0.
    """

    def test_action_injection(self, process):
        decision = _make_zero_decision(process)
        score_1, _ = process.get_score(decision=decision)
        decision.hyper_edge_sets["controllable_lines"].feature_array -= 1.0
        score_2, _ = process.get_score(decision=decision)
        assert score_2 != score_1

    def test_large_positive_delta_keeps_all_lines_connected(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_lines"].feature_array += 100.0
        process.get_score(decision=decision)
        connected = process.network.get_lines(attributes=["connected1"]).loc[process.controllable_lines.df.index, "connected1"]
        assert connected.all()

    def test_large_negative_delta_disconnects_all_lines(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_lines"].feature_array -= 100.0
        process.get_score(decision=decision)
        connected = process.network.get_lines(attributes=["connected1"]).loc[process.controllable_lines.df.index, "connected1"]
        assert (~connected).all()

    def test_threshold_delta_disconnects_all_lines(self, process):
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_lines"].feature_array -= 1.0
        process.get_score(decision=decision)
        connected = process.network.get_lines(attributes=["connected1"]).loc[process.controllable_lines.df.index, "connected1"]
        assert (~connected).all()

    def test_unitary_injection_disconnects_exactly_one_line(self, process):
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_lines.df)):
            decision.hyper_edge_sets["controllable_lines"].feature_array *= 0
            decision.hyper_edge_sets["controllable_lines"].feature_array[i] = -1.0
            process.get_score(decision=decision)
            connected = process.network.get_lines(attributes=["connected1"]).loc[
                process.controllable_lines.df.index, "connected1"
            ]
            disconnected = ~connected
            assert disconnected.sum() == 1, f"Expected 1 line disconnected, got {disconnected.sum()} (line index {i})"
            assert disconnected.index[disconnected][0] == process.controllable_lines.df.index[i]

    def test_simulation_converges_for_all_unitary_line_actions(self, process):
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_lines.df)):
            decision.hyper_edge_sets["controllable_lines"].feature_array *= 0
            decision.hyper_edge_sets["controllable_lines"].feature_array[i] = -1.0
            _, infos = process.get_score(decision=decision, step_with_metrics=True)
            assert infos["compute_score"]["converged"], f"Simulation did not converge for line index {i}"

    def test_unitary_action_injection(self, process):
        """Test that disconnecting each line individually produces a distinct generator Q profile."""
        gen_q_states = []
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_lines.df)):
            decision.hyper_edge_sets["controllable_lines"].feature_array *= 0
            decision.hyper_edge_sets["controllable_lines"].feature_array[i] = -1.0
            process.get_score(decision=decision)
            q = process.network.get_generators(attributes=["q"])["q"].to_numpy().copy()
            gen_q_states.append(q)

        for i in range(len(gen_q_states)):
            for j in range(i + 1, len(gen_q_states)):
                assert not np.allclose(gen_q_states[i], gen_q_states[j]), (
                    f"Lines {i} and {j} produced identical generator Q profiles"
                )


class TestGradientDescent:
    """Integration tests for gradient descent via the TensioProcess.get_gradient API."""

    def test_does_not_diverge(self, process):
        """Score stays finite and non-negative at every step."""
        n_steps = 50
        learning_rate = 1.0

        decision = _make_zero_decision(process)
        scores = []

        for _ in range(n_steps):
            grad, _ = process.get_gradient(decision=decision)
            _apply_gradient(decision, grad, learning_rate)
            score, _ = process.get_score(decision=decision)
            scores.append(score)

        assert all(np.isfinite(s) for s in scores), f"Score diverged: {scores}"
        assert all(s >= 0.0 for s in scores), f"Score became negative: {scores}"

    @pytest.mark.parametrize(
        "delta_shunts, delta_lines, delta_zones",
        [
            pytest.param(-2.0, 0.0, 0.0, id="shunts_pushed_off"),
            pytest.param(0.0, -1.0, 0.0, id="lines_at_threshold"),
            pytest.param(0.0, 0.0, -100.0, id="zones_lowered"),
            pytest.param(-1.5, 0.0, -50.0, id="shunts_off_svc_lowered"),
        ],
    )
    def test_score_decreases_from_various_starting_points(self, process, delta_shunts, delta_lines, delta_zones):
        """Score decreases and stays non-negative at each step from various suboptimal starting points."""
        n_steps = 5
        learning_rate = 1.0

        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_shunts"].feature_array[:] += delta_shunts
        decision.hyper_edge_sets["controllable_lines"].feature_array[:] += delta_lines
        decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array[:] += delta_zones

        initial_score, _ = process.get_score(decision=decision)
        scores = [initial_score]

        for _ in range(n_steps):
            grad, _ = process.get_gradient(decision=decision)
            _apply_gradient(decision, grad, learning_rate)
            score, _ = process.get_score(decision=decision)
            scores.append(score)

        assert all(np.isfinite(s) for s in scores), f"Score diverged: {scores}"
        assert all(s >= 0.0 for s in scores), f"Score became negative: {scores}"
        assert scores[-1] < initial_score, f"Score did not decrease: {initial_score:.4f} → {scores[-1]:.4f}"


class TestControllableSecondaryVoltageControlZones:
    """Tests for secondary voltage control zone injection via _inject_decision.

    The zone injection is continuous: new_target_v = initial_target_v + delta_svc_zones_factor * delta,
    with delta_svc_zones_factor=0.01. Unlike shunts and lines, there is no binarization.
    secondary voltage control zones directly set pilot bus voltage targets, so bus voltages (not just generator Q)
    distinguish zone actions.
    """

    def test_action_injection(self, process):
        decision = _make_zero_decision(process)
        score_1, _ = process.get_score(decision=decision)
        decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array += 1000.0
        score_2, _ = process.get_score(decision=decision)
        assert score_2 != score_1

    def test_zero_delta_preserves_target_v(self, process):
        initial_target_v = process.controllable_secondary_voltage_control_zones.df["target_v"].to_numpy()
        process.get_score(decision=_make_zero_decision(process))
        network_target_v = (
            process.network.get_extensions("secondaryVoltageControl", "zones")
            .loc[process.controllable_secondary_voltage_control_zones.df.index, "target_v"]
            .to_numpy()
        )
        np.testing.assert_allclose(network_target_v, initial_target_v)

    def test_positive_delta_increases_target_v(self, process):
        delta = 100.0
        initial_target_v = process.controllable_secondary_voltage_control_zones.df["target_v"].to_numpy()
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array += delta
        process.get_score(decision=decision)
        network_target_v = (
            process.network.get_extensions("secondaryVoltageControl", "zones")
            .loc[process.controllable_secondary_voltage_control_zones.df.index, "target_v"]
            .to_numpy()
        )
        np.testing.assert_allclose(network_target_v, initial_target_v + 0.01 * delta)

    def test_unitary_injection_shifts_exactly_one_zone(self, process):
        delta = 100.0
        initial_target_v = process.controllable_secondary_voltage_control_zones.df["target_v"].to_numpy()
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_secondary_voltage_control_zones.df)):
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array *= 0
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array[i] = delta
            process.get_score(decision=decision)
            network_target_v = (
                process.network.get_extensions("secondaryVoltageControl", "zones")
                .loc[process.controllable_secondary_voltage_control_zones.df.index, "target_v"]
                .to_numpy()
            )
            expected = initial_target_v.copy()
            expected[i] += 0.01 * delta
            np.testing.assert_allclose(network_target_v, expected)

    def test_simulation_converges_for_all_unitary_svc_zone_actions(self, process):
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_secondary_voltage_control_zones.df)):
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array *= 0
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array[i] = 100.0
            _, infos = process.get_score(decision=decision, step_with_metrics=True)
            assert infos["compute_score"]["converged"], \
                f"Simulation did not converge for secondary voltage control zone index {i}"

    def test_unitary_action_injection(self, process):
        """Test that shifting each zone's target_v individually produces a distinct bus voltage profile.

        Unlike shunts, secondary voltage control zones directly set pilot bus voltage targets, so bus voltages
        (not generator Q) are the relevant observable.
        """
        bus_voltage_states = []
        decision = _make_zero_decision(process)
        for i in range(len(process.controllable_secondary_voltage_control_zones.df)):
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array *= 0
            decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array[i] = 100.0
            process.get_score(decision=decision)
            v = process.network.get_buses(attributes=["v_mag"])["v_mag"].to_numpy().copy()
            bus_voltage_states.append(v)

        for i in range(len(bus_voltage_states)):
            for j in range(i + 1, len(bus_voltage_states)):
                assert not np.allclose(bus_voltage_states[i], bus_voltage_states[j]), (
                    f"secondary voltage control zones {i} and {j} produced identical bus voltage profiles"
                )


class TestControllableGenerators:
    """Generator voltage setpoints: continuous, ``target_v = initial_target_v + delta_generators_factor·
    nominal_v·delta`` (1 % of the nominal voltage per unit of delta by default), within the voltage limits."""

    key = "controllable_generators"

    def _target_v(self, process) -> np.ndarray:
        return process.network.get_generators(attributes=["target_v"]).loc[
            process.controllable_generators.df.index, "target_v"].to_numpy()

    def test_levers_are_the_regulating_generators_no_zone_drives(self, process):
        family = process.controllable_generators
        assert isinstance(family, ControllableGenerators)
        generators = process.network.get_generators(attributes=["voltage_regulator_on"])
        units = process.network.get_extensions("secondaryVoltageControl", "units")
        driven = set(units.index[units["participate"]])
        assert driven and not driven & set(family.df.index)
        assert set(family.df.index) == set(generators.index[generators["voltage_regulator_on"]]) - driven

    def test_zero_delta_preserves_target_v(self, process):
        initial = process.controllable_generators.df["target_v"].to_numpy()
        process.get_score(decision=_make_zero_decision(process))
        np.testing.assert_allclose(self._target_v(process), initial)

    def test_unitary_injection_shifts_exactly_one_setpoint(self, process):
        initial = process.controllable_generators.df["target_v"].to_numpy()
        decision = _make_zero_decision(process)
        family = process.controllable_generators
        assert family.delta_generators_factor == 0.01
        low, high = family.bounds()
        for i in (0, len(initial) // 2, len(initial) - 1):
            decision.hyper_edge_sets[self.key].feature_array *= 0
            decision.hyper_edge_sets[self.key].feature_array[i] = -0.5
            _, infos = process.get_score(decision=decision, step_with_metrics=True)
            assert infos["compute_score"]["converged"]
            expected = initial.copy()
            expected[i] -= 0.5 * 0.01 * family.nominal_v[i]
            assert low[i] < expected[i] < high[i]
            np.testing.assert_allclose(self._target_v(process), expected)

    def test_generators_regulating_the_same_bus_move_together(self, process):
        """One setpoint per regulated bus: the group moves by the mean of its deltas and shares the gradient."""
        family = process.controllable_generators
        df = family.df.copy()
        df.iloc[1, df.columns.get_loc("regulated_bus_id")] = df["regulated_bus_id"].iloc[0]
        shared = ControllableGenerators(df=df, delta_generators_factor=2.0)
        delta = np.zeros((len(df), 1))
        delta[0], delta[2] = 1.0, 1.0
        shift = shared.activation_logit(SimpleNamespace(feature_array=delta))
        np.testing.assert_allclose(shift[:3], [1.0, 1.0, 2.0])
        np.testing.assert_allclose(shared.relaxation(process.network)["scale"][:3], [0.5, 0.5, 1.0])

    def test_setpoints_stop_at_the_voltage_limits(self, process):
        """However large the delta, a setpoint stays within the voltage limits of its regulated bus, and the
        gradient no longer pushes it further out."""
        family = process.controllable_generators
        low, high = family.bounds()
        assert np.isfinite(low).all() and np.isfinite(high).all()
        levels = process.network.get_voltage_levels(attributes=["low_voltage_limit", "high_voltage_limit"])
        own = levels.loc[family.df["voltage_level_id"]]
        target_v = family.df["target_v"].to_numpy()
        np.testing.assert_allclose(low, np.minimum(own["low_voltage_limit"].to_numpy(), target_v))
        np.testing.assert_allclose(high, np.maximum(own["high_voltage_limit"].to_numpy(), target_v))

        for sign, bound in ((1.0, high), (-1.0, low)):
            pushed = SimpleNamespace(feature_array=np.full((len(family.df), 1), sign * 1000.0))
            np.testing.assert_allclose(family.target_v(pushed), bound)
            outward = np.full(len(family.df), -sign)  # a descent step subtracts the gradient
            np.testing.assert_array_equal(family.project_gradient(pushed, outward), 0.0)
            np.testing.assert_array_equal(family.project_gradient(pushed, -outward), -outward)

        process.get_score(decision=_make_zero_decision(process))  # leave the network at the zero decision

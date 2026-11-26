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

import tensio.process.process as process_module
from tensio.process import ControllableLines, ControllableSecondaryVoltageControlZones, ControllableShunts, TensioProcess

_CFG = DictConfig(
    {
        "controllable_shunts": {"init_shunt_factor": 1.0, "delta_shunt_factor": 1.0},
        "controllable_lines": {"init_lines_factor": 1.0, "delta_lines_factor": 1.0},
        "controllable_secondary_voltage_control_zones": {"init_svc_zones_factor": 1.0, "delta_svc_zones_factor": 0.01},
        "objective_function": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    }
)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_NETWORK_PATH = os.path.join(_TESTS_DIR, "data", "networks", "ieee118.xiidm")
_LINES_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_lines.csv")
_SHUNTS_PATH = os.path.join(_TESTS_DIR, "data", "config", "controllable_shunts.csv")
_SECONDARY_VOLTAGE_CONTROL_PATH = os.path.join(_TESTS_DIR, "data", "config", "secondary_voltage_control_zones.csv")


@pytest.fixture(scope="module")
def process():
    return TensioProcess.build_from_files(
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
        df = process.objective_function.lines_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"permanent_limit_1", "permanent_limit_2"}.issubset(df.columns)

    def test_twt_to_optimize_has_thermal_limits(self, process):
        df = process.objective_function.twt_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"permanent_limit_1", "permanent_limit_2"}.issubset(df.columns)

    def test_bus_to_optimize_has_voltage_limits(self, process):
        df = process.objective_function.bus_to_optimize
        assert isinstance(df, pd.DataFrame)
        assert {"high_voltage_limit", "low_voltage_limit"}.issubset(df.columns)

    def test_cfg_parameters_are_stored(self, process):
        obj = process.objective_function
        cfg = _CFG.objective_function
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
        # The light (get_info=False) path still surfaces LF status so callers can
        # detect/reject a diverged step and inspect Newton-Raphson iterations.
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=False)
        assert set(infos["compute_score"].keys()) == {"converged", "n_lf_iterations"}

    def test_with_info_has_expected_keys(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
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
        score, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
        assert infos["compute_score"]["score"] == pytest.approx(score)

    def test_with_info_individual_terms_are_non_negative(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
        for key in (
            "line_overflow_score",
            "twt_overflow_score",
            "bus_voltage_score",
            "line_joule_score",
            "twt_joule_score",
        ):
            assert infos["compute_score"][key] >= 0.0, f"{key} must be non-negative"

    def test_with_info_has_delta_keys(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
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
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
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
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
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
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
        assert infos["compute_score"]["delta_score"] == pytest.approx(0.0, abs=1e-6)

    def test_delta_is_measured_from_the_zero_decision(self, process):
        """The same decision scored twice with info reports the same delta, its score minus the zero
        decision's, whatever the network was left at by the previous call."""
        zero = _make_zero_decision(process)
        shifted = _make_zero_decision(process)
        shifted.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array += 100.0
        expected = process.get_score(decision=shifted)[0] - process.get_score(decision=zero)[0]
        assert abs(expected) > 1e-5, "the shift must move the score for this test to mean anything"

        deltas = [process.get_score(decision=shifted, get_info=True)[1]["compute_score"]["delta_score"]
                  for _ in range(2)]
        assert deltas == pytest.approx([expected, expected], abs=1e-7)

    def test_a_diverged_load_flow_scores_nan(self, process, monkeypatch):
        """A load flow that ends unconverged without raising scores NaN, not the finite sum of its
        partly-NaN state, and the gradient at that decision retreats."""
        monkeypatch.setattr(process_module, "run_simulation", lambda *args, **kwargs: False)
        decision = _make_zero_decision(process)
        decision.hyper_edge_sets["controllable_secondary_voltage_control_zones"].feature_array += 7.0  # not solved yet

        score, infos = process.get_score(decision=decision)
        assert np.isnan(score)
        assert infos["compute_score"]["converged"] is False

        _, ginfo = process.get_gradient(decision=decision)
        assert ginfo["compute_gradient"]["retreat"] is True

    def test_a_programming_error_is_raised_not_scored(self, process):
        """Only a failure reported by pypowsybl scores NaN or retreats: a decision missing a lever family
        is a caller bug and must raise."""
        decision = _make_zero_decision(process)
        del decision.hyper_edge_sets["controllable_lines"]
        with pytest.raises(KeyError):
            process.get_score(decision=decision)
        with pytest.raises(KeyError):
            process.get_gradient(decision=decision)

    def test_count_violations_matches_the_monitoring_metrics(self, process):
        """The score info carries no violation list; count_violations reads the solved state and agrees
        with the ``other`` counts of the same load flow."""
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
        other = infos["compute_score"]["other"]
        assert "violations" not in infos["compute_score"]
        assert process.count_violations() == (other["n_line_violations"] + other["n_twt_violations"]
                                              + other["n_bus_v_high"] + other["n_bus_v_low"])

    def test_monitoring_metrics_are_non_negative(self, process):
        _, infos = process.get_score(decision=_make_zero_decision(process), get_info=True)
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
            _, infos = process.get_score(decision=decision, get_info=True)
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
            _, infos = process.get_score(decision=decision, get_info=True)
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
            _, infos = process.get_score(decision=decision, get_info=True)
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

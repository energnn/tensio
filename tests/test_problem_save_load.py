# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Round-trip tests for :meth:`TensioProblem.save` / :meth:`TensioProblem.load`.

Covers two *different* topologies — IEEE-118 (the main fixture) and IEEE-300 — so the serialisation is
exercised on networks of very different size/shape. For each, the instance is serialised in every
supported IIDM format and reloaded; the reconstruction must be faithful (same context, a finite gradient
over every lever family, the run's loss weights and lever parameters taken at load). A final
test assembles a heterogeneous [IEEE-118, IEEE-300] batch straight from saved instances — the loader's
path (``TensioProblemBatch.create`` -> ``SavedSource`` -> ``TensioProblem.load``).

IEEE-300 is made load-flow-suitable on the fly (``_ieee300_tensio_network``) by disabling ratio-tap-changer
regulation (the scoring load-flow params set ``transformer_voltage_control_on``, which does not converge on
IEEE-300's transformers). The test config sets no ``countries`` filter, so IEEE-300's untagged substations
are monitored as they are.
"""

import json
import os
import pickle
import zipfile

import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
from omegaconf import DictConfig

from tensio.problem import TensioProblem
from tensio.problem_io import CODE_VERSION, FORMAT_NAME
from tensio.process import LeverParameters, LossParameters, SimulationParameters, TensioProcess
from tests.from_files import problem_from_files

_CFG = DictConfig({
    "levers": {"parameters": {
        "shunts": {"init_factor": 1.0, "delta_factor": 0.2},
        "lines": {"init_factor": 1.0, "delta_factor": 0.4},
        "zones": {"init_factor": 1.0, "delta_factor": 0.01},
    }},
    "loss": {
        "selection": {"min_nominal_v": 200.0},
        "parameters": {"epsilon_i": 0.05, "epsilon_v": 0.05, "lambda_i": 1.0, "lambda_v": 1.0, "lambda_j": 0.01},
    },
})

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_TESTS_DIR, "data")
_IEEE118 = (
    os.path.join(_DATA, "networks", "ieee118.xiidm"),
    os.path.join(_DATA, "config", "controllable_lines.csv"),
    os.path.join(_DATA, "config", "controllable_shunts.csv"),
    os.path.join(_DATA, "config", "secondary_voltage_control_zones.csv"),
)
_IEEE300_CFG_DIR = os.path.join(_DATA, "config", "ieee300")

_DECISION_FAMILIES = frozenset(
    {"controllable_shunts", "controllable_lines", "controllable_secondary_voltage_control_zones",
     "controllable_generators"}
)


def _ieee300_tensio_network(path: str) -> str:
    """Write a load-flow-suitable IEEE-300 (tap regulation off) to *path*; return it."""
    n = pn.create_ieee300()
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again
    # (1.17.0 per-unit regression): reading all columns throws on IEEE-300.
    rtc = n.get_ratio_tap_changers(attributes=["regulating"])
    if len(rtc):
        n.update_ratio_tap_changers(pd.DataFrame({"regulating": [False] * len(rtc)}, index=rtc.index))
    n.save(path, format="XIIDM")
    return path


@pytest.fixture(scope="module")
def ieee118_problem() -> TensioProblem:
    network_path, lines_path, shunts_path, secondary_voltage_control_path = _IEEE118
    return problem_from_files(
        network_path=network_path, lines_path=lines_path, shunts_path=shunts_path,
        secondary_voltage_control_path=secondary_voltage_control_path, cfg=_CFG
    )


@pytest.fixture(scope="module")
def ieee300_problem(tmp_path_factory) -> TensioProblem:
    network_path = _ieee300_tensio_network(str(tmp_path_factory.mktemp("ieee300") / "ieee300_fr.xiidm"))
    return problem_from_files(
        network_path=network_path,
        lines_path=os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
        shunts_path=os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
        secondary_voltage_control_path=os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv"),
        cfg=_CFG,
    )


@pytest.fixture(scope="module", params=["ieee118", "ieee300"])
def problem(request, ieee118_problem, ieee300_problem) -> TensioProblem:
    return {"ieee118": ieee118_problem, "ieee300": ieee300_problem}[request.param]


def _assert_context_equal(a, b) -> None:
    assert set(a.hyper_edge_sets) == set(b.hyper_edge_sets)
    for key in a.hyper_edge_sets:
        fa = a.hyper_edge_sets[key].feature_array
        fb = b.hyper_edge_sets[key].feature_array
        if fa is None or fb is None:  # e.g. the controllable_* placeholders — no context features
            assert fa is None and fb is None, key
            continue
        fa, fb = np.asarray(fa), np.asarray(fb)
        assert fa.shape == fb.shape, key
        assert np.allclose(fa, fb, atol=1e-6, equal_nan=True), key


def _to_former_layout(out, state: dict, code_version: int, problem_metadata: dict | None = None) -> None:
    """Turn the directory instance *out* (saved as JIIDM) into the layout of the versions before 4."""
    import gzip
    import shutil

    with open(out / "network.jiidm", "rb") as source, gzip.open(out / "network.jiidm.gz", "wb") as target:
        shutil.copyfileobj(source, target)
    os.remove(out / "network.jiidm")
    state["meta"] = {"code_version": code_version, "iidm_format": "JIIDM", "network_file": "network.jiidm.gz"}
    with open(out / "state.pkl", "wb") as f:
        pickle.dump(state, f)
    os.remove(out / "metadata.json")
    if problem_metadata is not None:
        with open(out / "metadata.json", "w") as f:
            json.dump(problem_metadata, f)


def test_save_as_zip_with_readable_metadata(tmp_path) -> None:
    """A path ending in .zip gives the archive; its metadata is readable alone and it loads back."""
    problem = TensioProblem.create(pn.load(_IEEE118[0]), name="instance_a", config_id="cfg",
                                   filter_tags={"region": "north"})
    ctx0, _ = problem.get_context()
    out = tmp_path / "sub" / "instance.zip"
    problem.save(path=str(out))
    assert zipfile.is_zipfile(out) and not (tmp_path / "sub" / "instance.zip.partial").exists()

    with zipfile.ZipFile(out) as archive:
        assert archive.namelist() == ["metadata.json", "network.biidm", "state.pkl"]
        plain = json.loads(archive.read("metadata.json"))
    metadata = TensioProblem.read_metadata(path=str(out))
    assert metadata == plain
    assert metadata["format"] == FORMAT_NAME and metadata["code_version"] == CODE_VERSION
    assert metadata["network"] == {"file": "network.biidm", "iidm_format": "BIIDM"}
    assert metadata["levers"] == {family.key: len(family.df) for family in problem.process.families}
    assert metadata["problem_metadata"]["name"] == "instance_a"
    assert metadata["problem_metadata"]["filter_tags"] == {"region": "north"}
    assert metadata["created"].endswith("+00:00")

    loaded = TensioProblem.load(path=str(out))
    _assert_context_equal(ctx0, loaded.get_context()[0])
    assert loaded.get_metadata()["name"] == "instance_a"
    assert loaded.get_metadata()["context_shape"] == metadata["problem_metadata"]["context_shape"]
    assert loaded.get_metadata() == problem.get_metadata()
    assert problem.get_metadata()["code_version"] == CODE_VERSION
    assert problem.get_metadata()["decision_shape"] == problem.get_zero_decision()[0].true_shape.to_jsonable_dict()


def test_problem_without_name_has_no_metadata(ieee118_problem: TensioProblem) -> None:
    with pytest.raises(ValueError, match="name"):
        ieee118_problem.get_metadata()


@pytest.mark.parametrize("kwargs", [{"config_id": "cfg"}, {"filter_tags": {"region": "north"}}])
def test_create_refuses_metadata_without_a_name(kwargs) -> None:
    with pytest.raises(ValueError, match="give a name"):
        TensioProblem.create(pn.create_ieee14(), **kwargs)


def test_read_metadata_does_not_load_the_instance(ieee118_problem: TensioProblem, tmp_path, monkeypatch) -> None:
    out = tmp_path / "instance.zip"
    ieee118_problem.save(path=str(out))
    monkeypatch.setattr(pn, "load", lambda *a, **k: pytest.fail("the network was loaded"))
    monkeypatch.setattr(pickle, "loads", lambda *a, **k: pytest.fail("the state was read"))
    metadata = TensioProblem.read_metadata(path=str(out))
    assert metadata["code_version"] == CODE_VERSION and metadata["problem_metadata"] is None


def test_load_reads_version_3(ieee118_problem: TensioProblem, tmp_path) -> None:
    """A version 3 instance (former layout, zipped) loads, and its metadata has the current keys."""
    import shutil

    ctx0, _ = ieee118_problem.get_context()
    out = tmp_path / "instance_v3"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")
    with open(out / "state.pkl", "rb") as f:
        state = pickle.load(f)
    raw = {"name": "old", "config_id": "cfg", "code_version": 3, "context_shape": {}, "decision_shape": {},
           "storage_path": "", "filter_tags": {}}
    _to_former_layout(out, state, code_version=3, problem_metadata=raw)
    archive = shutil.make_archive(str(tmp_path / "instance_v3_zip"), "zip", str(out))

    metadata = TensioProblem.read_metadata(path=archive)
    assert metadata["code_version"] == 3 and metadata["problem_metadata"] == raw
    assert metadata["network"] == {"file": "network.jiidm.gz", "iidm_format": "JIIDM"}
    loaded = TensioProblem.load(path=archive)
    _assert_context_equal(ctx0, loaded.get_context()[0])
    assert loaded.get_metadata()["name"] == "old"
    assert len(loaded.process.controllable_generators.df) == len(ieee118_problem.process.controllable_generators.df)


def test_load_from_zip(ieee118_problem: TensioProblem, tmp_path) -> None:
    # The feature store's download_dataset writes each instance as a zip FILE (unzip=False), exactly as
    # `shutil.make_archive(dir, "zip", dir)` would — contents at the archive root. load() must accept that
    # zip directly (via is_zipfile), not only an unpacked directory. Regression for the training-eval
    # NotADirectoryError on trainDir/<uuid>/state.pkl.
    import shutil

    ctx0, _ = ieee118_problem.get_context()

    out = tmp_path / "instance"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")
    zip_base = tmp_path / "instance_zip"
    shutil.make_archive(str(zip_base), "zip", str(out))  # -> instance_zip.zip, files at root
    zip_path = str(zip_base) + ".zip"

    loaded = TensioProblem.load(path=zip_path)  # a FILE, not a directory
    ctx1, _ = loaded.get_context()
    _assert_context_equal(ctx0, ctx1)

    zero_decision, _ = loaded.get_zero_decision()
    grad, _ = loaded.get_gradient(decision=zero_decision)
    assert _DECISION_FAMILIES <= set(grad.hyper_edge_sets)


def test_load_migrates_svc_pilot_nominal_v(ieee118_problem: TensioProblem, tmp_path) -> None:
    """Old saved instances predate ControllableSecondaryVoltageControlZones.pilot_nominal_v."""
    out = tmp_path / "old_instance"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")

    state_path = out / "state.pkl"
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    state["controllable_secondary_voltage_control_zones"].pop("pilot_nominal_v", None)
    with open(state_path, "wb") as f:
        pickle.dump(state, f)

    loaded = TensioProblem.load(path=str(out))
    zero_decision, _ = loaded.get_zero_decision()
    values = loaded.process.lever_metric_values(zero_decision)

    nominal_v = values["controllable_secondary_voltage_control_zones"]["nominal_v"]
    assert len(nominal_v) == len(loaded.process.controllable_secondary_voltage_control_zones.df)
    assert hasattr(loaded.process.controllable_secondary_voltage_control_zones, "pilot_nominal_v")


def test_load_reuses_serialized_context(ieee118_problem: TensioProblem, tmp_path, monkeypatch) -> None:
    """Current instances must not pay the network-to-graph conversion cost on load."""
    out = tmp_path / "instance_with_context"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")

    def unexpected_context_extraction(*args, **kwargs):
        raise AssertionError("load should reuse the saved context")

    monkeypatch.setattr("tensio.problem.TensioProcess.extract_context", unexpected_context_extraction)
    loaded = TensioProblem.load(path=str(out))
    _assert_context_equal(ieee118_problem.context, loaded.context)


def test_load_rebuilds_context_for_legacy_instance(ieee118_problem: TensioProblem, tmp_path, monkeypatch, caplog) -> None:
    """Instances written before context persistence remain loadable."""
    out = tmp_path / "legacy_instance"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")

    state_path = out / "state.pkl"
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    state.pop("context")
    with open(state_path, "wb") as f:
        pickle.dump(state, f)

    calls = 0
    original_extract_context = TensioProcess.extract_context

    def counted_context_extraction(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_extract_context(*args, **kwargs)

    monkeypatch.setattr(TensioProcess, "extract_context", counted_context_extraction)
    loaded = TensioProblem.load(path=str(out))
    assert calls == 1
    assert "has no saved context; rebuilding it from the network" in caplog.text
    _assert_context_equal(ieee118_problem.context, loaded.context)


@pytest.mark.parametrize("iidm_format", ["JIIDM", "BIIDM", "XIIDM"])
def test_save_load_round_trip(problem: TensioProblem, tmp_path, iidm_format: str) -> None:
    # Capture the context immediately before saving so it reflects the same network state that is
    # serialised (get_gradient below would run a load flow and mutate the network, so keep it after).
    ctx0, _ = problem.get_context()

    out = tmp_path / f"instance_{iidm_format.lower()}"
    problem.save(path=str(out), iidm_format=iidm_format)

    ext = {"JIIDM": "jiidm", "BIIDM": "biidm", "XIIDM": "xiidm"}[iidm_format]
    assert sorted(os.listdir(out)) == ["metadata.json", f"network.{ext}", "state.pkl"]

    loaded = TensioProblem.load(path=str(out))

    # The reconstructed context matches the network that was saved.
    ctx1, _ = loaded.get_context()
    _assert_context_equal(ctx0, ctx1)

    # The loaded problem produces a finite gradient over every lever family.
    zero_decision, _ = loaded.get_zero_decision()
    grad, _ = loaded.get_gradient(decision=zero_decision)
    assert _DECISION_FAMILIES <= set(grad.hyper_edge_sets)
    for key in _DECISION_FAMILIES:
        arr = np.asarray(grad.hyper_edge_sets[key].feature_array)
        assert np.all(np.isfinite(arr)), key

    # The parameters the instance was built with come back as they were.
    assert loaded.process.levers.parameters == problem.process.levers.parameters
    assert loaded.process.loss.parameters == problem.process.loss.parameters
    assert loaded.process.loss.parameters.lambda_j == pytest.approx(0.01)

    # A run's parameters replace the saved ones at load, all of them; the instance keeps its own selections
    # (levers, monitored elements).
    run = TensioProblem.load(
        path=str(out),
        lever_parameters=LeverParameters(shunts={"beta": 2.0}, generators={"delta_factor": 0.02}),
        simulation_parameters=SimulationParameters(retreat_scale=0.5),
        loss_parameters=LossParameters(lambda_j=0.5))
    assert run.process.loss.parameters == LossParameters(lambda_j=0.5)  # defaults included
    assert run.process.simulation.parameters == SimulationParameters(retreat_scale=0.5)
    assert loaded.process.simulation.parameters == problem.process.simulation.parameters
    assert run.process.controllable_shunts.parameters.beta == pytest.approx(2.0)
    assert run.process.controllable_shunts.parameters.delta_factor == pytest.approx(1.0)  # the default, not the saved 0.2
    assert run.process.controllable_generators.parameters.delta_factor == pytest.approx(0.02)
    assert run.process.loss.lines_to_optimize.equals(loaded.process.loss.lines_to_optimize)
    for key in _DECISION_FAMILIES:
        assert getattr(run.process, key).df.index.equals(getattr(loaded.process, key).df.index), key
    # The parameters of a problem are what another one may be loaded with.
    again = TensioProblem.load(path=str(out), lever_parameters=run.process.levers.parameters)
    assert again.process.controllable_shunts.parameters.beta == pytest.approx(2.0)
    assert again.process.loss.parameters.lambda_j == pytest.approx(0.01)


def test_changing_lever_parameters_solves_again(ieee118_problem) -> None:
    """A lever parameter changes what the same decision injects, so the next score must solve again, however
    the parameter was set."""
    process = ieee118_problem.process
    decision, _ = ieee118_problem.get_zero_decision()
    saved = process.levers.parameters
    try:
        ieee118_problem.get_score(decision=decision)
        before = process.simulation.solved_at
        process.levers.parameters = LeverParameters(shunts={"delta_factor": 3.0})
        ieee118_problem.get_score(decision=decision)
        assert process.simulation.solved_at != before
    finally:
        process.use_parameters(lever_parameters=saved)


def test_use_parameters_replaces_nothing_when_one_is_refused(ieee118_problem) -> None:
    process = ieee118_problem.process
    saved = process.levers.parameters
    with pytest.raises(TypeError, match="LossParameters"):
        process.use_parameters(lever_parameters=LeverParameters(shunts={"delta_factor": 3.0}),
                               loss_parameters={"lambda_j": 0.5})
    assert process.levers.parameters == saved


def test_batch_loads_two_topologies(ieee118_problem, ieee300_problem, tmp_path, actor_pool) -> None:
    """A heterogeneous [IEEE-118, IEEE-300] batch assembles straight from saved instances — the loader's
    path: TensioProblemBatch.create -> SavedSource -> TensioProblem.load."""
    from energnn.graph import max_shape

    from tensio.training.batch import TensioProblemBatch
    from tensio.training.collation import normalize_shape
    from tensio.training.sources import SavedSource

    path_118 = tmp_path / "member_ieee118"
    path_300 = tmp_path / "member_ieee300"
    ieee118_problem.save(path=str(path_118), iidm_format="JIIDM")
    ieee300_problem.save(path=str(path_300), iidm_format="JIIDM")

    # Per-family max shape across the two topologies (what the dataset would carry).
    contexts = [ieee118_problem.get_context()[0], ieee300_problem.get_context()[0]]
    zero_decisions = [ieee118_problem.get_zero_decision()[0], ieee300_problem.get_zero_decision()[0]]
    context_max_shape = normalize_shape(max_shape([c.true_shape for c in contexts]))
    zero_decision_max_shape = normalize_shape(max_shape([z.true_shape for z in zero_decisions]))

    batch = TensioProblemBatch.create(
        [SavedSource(str(path_118)), SavedSource(str(path_300))],
        actor_pool,
        context_max_shape=context_max_shape,
        zero_decision_max_shape=zero_decision_max_shape,
    )

    # Padding is the per-family max across the two very different networks.
    hes = batch.context.hyper_edge_sets
    assert hes["controllable_shunts"].n_obj == 14  # IEEE-300 drives it (14 > 118's 13)
    assert hes["controllable_lines"].n_obj == 8     # IEEE-300 drives it (8 > 118's 4)
    assert hes["controllable_secondary_voltage_control_zones"].n_obj == 3
    assert batch.context.is_batch

    grad, _ = batch.get_gradient(decision=batch.zero_decision)
    assert grad.is_batch
    assert _DECISION_FAMILIES <= set(grad.hyper_edge_sets)
    l2 = np.sqrt(
        sum(float(np.nansum(np.asarray(h.feature_array) ** 2)) for h in grad.hyper_edge_sets.values())
    )
    assert np.isfinite(l2) and l2 > 0.0


def test_load_upgrades_version_1(ieee118_problem: TensioProblem, tmp_path) -> None:
    """A version 1 instance (secondary voltage control family under its old names, no generator family) loads
    as the current one it becomes: same factors and score, same gradient on the families it has, and no
    generator lever. Delete with problem_io's version 1 compatibility."""
    out = tmp_path / "instance_v1"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")
    state_path = out / "state.pkl"
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    zones = state.pop("controllable_secondary_voltage_control_zones")
    old_names = {"init_svc_zones_factor": "init_rst_zones_factor", "delta_svc_zones_factor": "delta_rst_zones_factor"}
    state["controllable_rst_zones"] = {old_names.get(name, name): value for name, value in zones.items()}
    state.pop("controllable_generators")
    _to_former_layout(out, state, code_version=1)

    loaded = TensioProblem.load(path=str(out))
    expected = ieee118_problem.process.controllable_secondary_voltage_control_zones
    upgraded = loaded.process.controllable_secondary_voltage_control_zones
    assert upgraded.parameters == expected.parameters
    assert upgraded.parameters.delta_factor == pytest.approx(0.01)  # not the default: read from the old names
    assert not hasattr(upgraded, "init_rst_zones_factor")

    _assert_loads_without_generator_levers(loaded, ieee118_problem)


def _assert_loads_without_generator_levers(loaded: TensioProblem, original: TensioProblem) -> None:
    """*loaded*, read from an instance saved before the generator family, is *original* minus its generator
    levers: same score at the zero decision, same gradient on the other families."""
    assert loaded.process.controllable_generators.df.empty
    zero, _ = loaded.get_zero_decision()
    assert zero.hyper_edge_sets["controllable_generators"].n_obj == 0
    expected_zero, _ = original.get_zero_decision()
    assert loaded.get_score(decision=zero)[0] == pytest.approx(original.get_score(decision=expected_zero)[0], rel=1e-9)
    loaded_gradient, info = loaded.get_gradient(decision=zero, step_with_metrics=True)
    assert not info["compute_gradient"].get("retreat"), info
    expected_gradient, _ = original.get_gradient(decision=expected_zero)
    for key, hes in expected_gradient.hyper_edge_sets.items():
        if key != "controllable_generators":
            np.testing.assert_allclose(loaded_gradient.hyper_edge_sets[key].feature_array, hes.feature_array,
                                       rtol=1e-6, atol=1e-9)


def test_load_upgrades_version_2(ieee118_problem: TensioProblem, tmp_path) -> None:
    """A version 2 instance (saved before the generator voltage setpoint family, its context without the
    generators' hyper-edge set) loads with no generator lever and a rebuilt context. Delete with problem_io's
    version 2 compatibility."""
    out = tmp_path / "instance_v2"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")
    state_path = out / "state.pkl"
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    state.pop("controllable_generators")
    state["context"].hyper_edge_sets.pop("controllable_generators")
    _to_former_layout(out, state, code_version=2)

    loaded = TensioProblem.load(path=str(out))
    assert loaded.context.hyper_edge_sets["controllable_generators"].n_obj == 0
    _assert_loads_without_generator_levers(loaded, ieee118_problem)


def test_load_rejects_code_version_mismatch(ieee118_problem, tmp_path, monkeypatch) -> None:
    out = tmp_path / "instance_versioned"
    ieee118_problem.save(path=str(out), iidm_format="JIIDM")
    monkeypatch.setattr("tensio.problem_io.CODE_VERSION", CODE_VERSION + 1)
    with pytest.raises(ValueError, match="code version"):
        TensioProblem.load(path=str(out))


def test_save_rejects_unknown_format(ieee118_problem, tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported iidm_format"):
        ieee118_problem.save(path=str(tmp_path / "bad"), iidm_format="CIM")

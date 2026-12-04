# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Tests for tensio.feature_store: the problem, the batch and the loader plugged into a feature store, and
that the rest of tensio does without it.

The store is a local directory (tests.local_feature_store), which holds the instances as a feature store does
and serves them to the actors; the real client is only driven up to its HTTP request.
"""

import json
import os
import pickle
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pypowsybl.network as pn
import pytest
from energnn_feature_store_client import FeatureStoreClient, ProblemMetadata
from omegaconf import DictConfig

from tensio.feature_store import FeatureStoreProblem, FeatureStoreProblemBatch, FeatureStoreProblemLoader
from tensio.feature_store.sources import FeatureStoreSource
from tensio.problem import TensioProblem
from tensio.problem_io import CODE_VERSION
from tensio.process import LeverParameters, LossParameters, SimulationParameters
from tensio.training import TensioProblemBatch, TensioProblemLoader
from tensio.training.actor import TensioProblemRay
from tests.from_files import descriptions
from tests.local_feature_store import LocalFeatureStoreClient, dataset_of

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

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_IEEE118 = {
    "network_path": os.path.join(_DATA, "networks", "ieee118.xiidm"),
    "lines_path": os.path.join(_DATA, "config", "controllable_lines.csv"),
    "shunts_path": os.path.join(_DATA, "config", "controllable_shunts.csv"),
    "secondary_voltage_control_path": os.path.join(_DATA, "config", "secondary_voltage_control_zones.csv"),
}
_IEEE300_CFG_DIR = os.path.join(_DATA, "config", "ieee300")
_RUN = {"lever_parameters": LeverParameters(shunts={"beta": 2.0}),
        "simulation_parameters": SimulationParameters(retreat_scale=0.1),
        "loss_parameters": LossParameters(lambda_j=0.5)}


def _ieee300_network() -> pn.Network:
    """A load-flow-suitable IEEE-300 (tap regulation off)."""
    n = pn.create_ieee300()
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again
    # (1.17.0 per-unit regression): reading all columns throws on IEEE-300.
    rtc = n.get_ratio_tap_changers(attributes=["regulating"])
    if len(rtc):
        n.update_ratio_tap_changers(pd.DataFrame({"regulating": [False] * len(rtc)}, index=rtc.index))
    return n


def _ieee118_problem(name: str = "ieee118", **metadata) -> FeatureStoreProblem:
    network_path, lever_paths = _IEEE118["network_path"], {k: v for k, v in _IEEE118.items() if k != "network_path"}
    return FeatureStoreProblem(pn.load(network_path), name=name, **metadata, **descriptions(_CFG, **lever_paths))


@pytest.fixture(scope="module")
def ieee118_problem() -> FeatureStoreProblem:
    return _ieee118_problem(config_id="cfg", filter_tags={"region": "north"})


@pytest.fixture(scope="module")
def ieee300_problem() -> FeatureStoreProblem:
    return FeatureStoreProblem(_ieee300_network(), name="ieee300", config_id="cfg", **descriptions(
        _CFG, lines_path=os.path.join(_IEEE300_CFG_DIR, "controllable_lines.csv"),
        shunts_path=os.path.join(_IEEE300_CFG_DIR, "controllable_shunts.csv"),
        secondary_voltage_control_path=os.path.join(_IEEE300_CFG_DIR, "secondary_voltage_control_zones.csv")))


@pytest.fixture(scope="module")
def store(tmp_path_factory, ieee118_problem, ieee300_problem) -> LocalFeatureStoreClient:
    """A local feature store holding the two problems."""
    client = LocalFeatureStoreClient(tmp_path_factory.mktemp("feature_store"))
    assert client.register_instance(ieee118_problem) and client.register_instance(ieee300_problem)
    return client


def _mock_pool(max_actors: int):
    """A stand-in TensioActorPool whose actors are mocks: no Ray."""
    return SimpleNamespace(actors=[MagicMock(spec=TensioProblemRay) for _ in range(max_actors)], max_actors=max_actors)


def _assert_graph_equal(a, b) -> None:
    assert set(a.hyper_edge_sets) == set(b.hyper_edge_sets)
    for key in a.hyper_edge_sets:
        fa, fb = a.hyper_edge_sets[key].feature_array, b.hyper_edge_sets[key].feature_array
        if fa is None or fb is None:
            assert fa is None and fb is None, key
            continue
        np.testing.assert_allclose(np.asarray(fa), np.asarray(fb), rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=key)


# ---------------------------------------------------------------------------
# FeatureStoreProblem
# ---------------------------------------------------------------------------


class TestProblem:
    def test_is_a_problem_with_metadata(self, ieee118_problem):
        """The metadata declared at creation, completed with the code version and the two shapes."""
        assert isinstance(ieee118_problem, TensioProblem)
        metadata = ieee118_problem.get_metadata()
        assert isinstance(metadata, ProblemMetadata)
        assert (metadata.name, metadata.config_id, metadata.filter_tags) == ("ieee118", "cfg", {"region": "north"})
        assert metadata.code_version == CODE_VERSION == FeatureStoreProblem.get_code_version()
        assert metadata.context_shape == ieee118_problem.get_context()[0].true_shape.to_jsonable_dict()
        assert metadata.decision_shape == ieee118_problem.get_zero_decision()[0].true_shape.to_jsonable_dict()

    def test_a_name_is_required(self):
        with pytest.raises(TypeError, match="name"):
            FeatureStoreProblem(pn.create_ieee14())

    def test_is_built_as_the_base_problem(self, ieee118_problem):
        """The same network and descriptions give the same problem, with or without a feature store."""
        base = TensioProblem(pn.load(_IEEE118["network_path"]), **descriptions(
            _CFG, **{k: v for k, v in _IEEE118.items() if k != "network_path"}))
        _assert_graph_equal(base.get_context()[0], ieee118_problem.get_context()[0])
        zero, _ = base.get_zero_decision()
        assert base.get_score(decision=zero)[0] == ieee118_problem.get_score(decision=zero)[0]

    def test_saves_and_loads_its_metadata(self, ieee118_problem, tmp_path):
        """The metadata is the ``problem_metadata`` of the instance's metadata.json, read without loading the
        instance, and comes back at load."""
        out = tmp_path / "instance.zip"
        ieee118_problem.save(path=str(out))
        with zipfile.ZipFile(out) as archive:
            plain = json.loads(archive.read("metadata.json"))
        assert plain == FeatureStoreProblem.read_metadata(path=str(out))
        assert plain["problem_metadata"] == dict(ieee118_problem.get_metadata())

        loaded = FeatureStoreProblem.load(path=str(out))
        assert type(loaded) is FeatureStoreProblem
        assert isinstance(loaded.get_metadata(), ProblemMetadata)
        assert loaded.get_metadata() == ieee118_problem.get_metadata()
        _assert_graph_equal(ieee118_problem.get_context()[0], loaded.get_context()[0])

    def test_load_takes_the_parameters_of_a_run(self, ieee118_problem, tmp_path):
        out = tmp_path / "instance.zip"
        ieee118_problem.save(path=str(out))
        loaded = FeatureStoreProblem.load(path=str(out), **_RUN)
        assert loaded.process.loss.parameters == _RUN["loss_parameters"]
        assert loaded.process.simulation.parameters == _RUN["simulation_parameters"]
        assert loaded.process.levers.parameters == _RUN["lever_parameters"]
        assert loaded.get_metadata() == ieee118_problem.get_metadata()

    def test_the_base_problem_reads_it_without_its_metadata(self, ieee118_problem, tmp_path):
        out = tmp_path / "instance.zip"
        ieee118_problem.save(path=str(out))
        loaded = TensioProblem.load(path=str(out))
        assert type(loaded) is TensioProblem and not hasattr(loaded, "metadata")
        _assert_graph_equal(ieee118_problem.get_context()[0], loaded.get_context()[0])

    def test_an_instance_saved_without_metadata_has_none(self, tmp_path):
        out = tmp_path / "instance.zip"
        TensioProblem(pn.create_ieee14()).save(path=str(out))
        loaded = FeatureStoreProblem.load(path=str(out))
        assert loaded.metadata is None
        with pytest.raises(ValueError, match="no feature store metadata"):
            loaded.get_metadata()

    def test_load_reads_the_metadata_of_a_version_3_instance(self, ieee118_problem, tmp_path):
        """Before version 4 the instance's metadata.json WAS the feature store metadata, and its state held
        the description of the file."""
        out = tmp_path / "instance_v3"
        ieee118_problem.save(path=str(out), iidm_format="JIIDM")
        with open(out / "state.pkl", "rb") as f:
            state = pickle.load(f)
        raw = {"name": "old", "config_id": "cfg", "code_version": 3, "context_shape": {}, "decision_shape": {},
               "storage_path": "", "filter_tags": {}, "added_by_a_later_store": 1}
        state["meta"] = {"code_version": 3, "iidm_format": "JIIDM", "network_file": "network.jiidm"}
        with open(out / "state.pkl", "wb") as f:
            pickle.dump(state, f)
        with open(out / "metadata.json", "w") as f:
            json.dump(raw, f)
        archive = shutil.make_archive(str(tmp_path / "instance_v3_zip"), "zip", str(out))

        loaded = FeatureStoreProblem.load(path=archive)
        assert isinstance(loaded.get_metadata(), ProblemMetadata) and loaded.get_metadata() == raw
        _assert_graph_equal(ieee118_problem.get_context()[0], loaded.get_context()[0])

    def test_registers_with_the_real_client(self, tmp_path):
        """FeatureStoreClient.register_instance reads the metadata, saves the problem and uploads the archive:
        what it would send to the store loads back as the same problem, under the storage path it was given."""
        problem, sent = _ieee118_problem("registered", config_id="cfg"), {}

        def post(url, params, files):
            sent.update(url=url, params=params, archive=files["instance_file"].read(),
                        instance=json.loads(files["instance"][1]))
            return MagicMock(status_code=200)

        client = FeatureStoreClient(project_name="project", feature_store_url="http://store")
        with patch("energnn_feature_store_client.feature_store_client.requests.post", side_effect=post):
            assert client.register_instance(problem)

        assert sent["url"] == "http://store/instance" and sent["params"] == {"project_name": "project"}
        assert sent["instance"] == dict(problem.get_metadata()) and sent["instance"]["storage_path"]
        archive = tmp_path / "uploaded.zip"
        archive.write_bytes(sent["archive"])
        loaded = FeatureStoreProblem.load(path=str(archive))
        assert loaded.get_metadata() == problem.get_metadata()
        _assert_graph_equal(problem.get_context()[0], loaded.get_context()[0])


# ---------------------------------------------------------------------------
# FeatureStoreSource
# ---------------------------------------------------------------------------


class TestSource:
    def test_downloads_then_loads_with_the_parameters_of_the_run(self, store, ieee118_problem):
        source = FeatureStoreSource({"name": "ieee118", "config_id": "cfg", "code_version": CODE_VERSION}, store,
                                    **_RUN)
        assert source.label == "ieee118"
        problem = source.load()
        assert type(problem) is TensioProblem
        assert problem.process.loss.parameters == _RUN["loss_parameters"]
        _assert_graph_equal(ieee118_problem.get_context()[0], problem.get_context()[0])

    def test_asks_the_client_for_the_instance_and_cleans_up(self, store):
        """The instance is asked for by its three keys, into a directory of its own, as a zip, and nothing
        of it is left on disk once it is loaded."""
        instance = {"name": "ieee118", "config_id": "cfg", "code_version": CODE_VERSION}
        with patch.object(LocalFeatureStoreClient, "download_instance", autospec=True,
                          side_effect=LocalFeatureStoreClient.download_instance) as download:
            FeatureStoreSource(instance, store).load()
        kwargs = download.call_args.kwargs
        assert {key: kwargs[key] for key in instance} == instance and kwargs["unzip"] is False
        assert not os.path.exists(kwargs["output_dir"])

    def test_a_failed_download_is_raised_for_the_actor_to_report(self, store):
        with pytest.raises(Exception, match="does not exist"):
            FeatureStoreSource({"name": "unknown", "config_id": "cfg", "code_version": CODE_VERSION}, store).load()


# ---------------------------------------------------------------------------
# FeatureStoreProblemBatch
# ---------------------------------------------------------------------------


class TestBatch:
    def test_batch_of_two_topologies(self, store, actor_pool, ieee118_problem, ieee300_problem):
        """A heterogeneous [IEEE-118, IEEE-300] batch assembles from the instances of a store, each
        downloaded and loaded by its own actor, with the parameters of the run."""
        instances = [ieee118_problem.get_metadata(), ieee300_problem.get_metadata()]
        batch = FeatureStoreProblemBatch(instances, store, actor_pool=actor_pool, loss_parameters=_RUN["loss_parameters"])
        assert isinstance(batch, TensioProblemBatch)
        assert batch.names == ["ieee118", "ieee300"] and batch.failures == []

        # Padding is the per-family max across the two very different networks.
        hes = batch.context.hyper_edge_sets
        assert hes["controllable_shunts"].n_obj == 14  # IEEE-300 drives it (14 > 118's 13)
        assert hes["controllable_lines"].n_obj == 8     # IEEE-300 drives it (8 > 118's 4)
        assert hes["controllable_secondary_voltage_control_zones"].n_obj == 3
        assert batch.context.is_batch

        zero, _ = batch.get_zero_decision()
        scores, _ = batch.get_score(decision=zero)
        # The members score with the run's loss parameters, not with the ones they were saved with.
        saved = [problem.get_score(decision=problem.get_zero_decision()[0])[0]
                 for problem in (ieee118_problem, ieee300_problem)]
        assert np.all(np.isfinite(scores)) and not np.allclose(scores, saved)
        grad, _ = batch.get_gradient(decision=zero)
        assert grad.is_batch
        l2 = np.sqrt(sum(float(np.nansum(np.asarray(h.feature_array) ** 2)) for h in grad.hyper_edge_sets.values()))
        assert np.isfinite(l2) and l2 > 0.0

    def test_an_instance_the_store_does_not_hold_is_dropped(self, store, actor_pool, ieee118_problem):
        unknown = {**ieee118_problem.get_metadata(), "name": "unknown"}
        batch = FeatureStoreProblemBatch([unknown, ieee118_problem.get_metadata()], store, actor_pool=actor_pool)
        assert batch.names == ["ieee118"] and [f.name for f in batch.failures] == ["unknown"]


# ---------------------------------------------------------------------------
# FeatureStoreProblemLoader
# ---------------------------------------------------------------------------


class TestLoader:
    def test_reads_the_dataset_without_building_anything(self, store, ieee118_problem, ieee300_problem):
        """The instances, the client, the run's parameters and the two largest shapes the dataset declares:
        the construction asks no actor for anything."""
        dataset = dataset_of([ieee118_problem.get_metadata(), ieee300_problem.get_metadata()])
        with patch.object(TensioProblemBatch, "_from_sources") as from_sources:
            loader = FeatureStoreProblemLoader(dataset, store, 2, actor_pool=_mock_pool(2), **_RUN)
        from_sources.assert_not_called()
        assert isinstance(loader, TensioProblemLoader) and len(loader) == 1
        assert loader.dataset is dataset and loader.client is store

        assert all(isinstance(source, FeatureStoreSource) for source in loader.sources)
        assert [source.instance for source in loader.sources] == [
            {"name": name, "config_id": "cfg", "code_version": CODE_VERSION} for name in ("ieee118", "ieee300")]
        for source in loader.sources:
            assert source.client is store
            for name, parameters in _RUN.items():
                assert getattr(source, name) is parameters, name

        levers = loader.jit_pad_shapes["levers"]
        assert levers["controllable_shunts"] == 14 and levers["controllable_lines"] == 8
        context = ieee300_problem.get_context()[0].true_shape["hyper_edge_sets"]
        assert loader.jit_pad_shapes["n_bus"] == int(np.asarray(context["buses"]).reshape(-1)[0])

    def test_instances_keep_their_parameters_by_default(self, store, ieee118_problem):
        loader = FeatureStoreProblemLoader(dataset_of([ieee118_problem.get_metadata()]), store, 1,
                                           actor_pool=_mock_pool(1))
        source, = loader.sources
        assert (source.lever_parameters, source.simulation_parameters, source.loss_parameters) == (None, None, None)

    def test_iterates_over_the_dataset(self, store, actor_pool, ieee118_problem, ieee300_problem):
        """One instance per batch: each batch is a batch of the store, padded to the largest of the dataset
        even when its own member is the smaller one."""
        dataset = dataset_of([ieee118_problem.get_metadata(), ieee300_problem.get_metadata()])
        loader = FeatureStoreProblemLoader(dataset, store, 1, actor_pool=actor_pool)
        names = []
        for batch in loader:
            assert type(batch) is FeatureStoreProblemBatch
            names += batch.names
            decision, _ = batch.get_zero_decision()
            assert decision.hyper_edge_sets["controllable_shunts"].n_obj == 14
            scores, _ = batch.get_score(decision=decision)
            gradient, _ = batch.get_gradient(decision=decision)
            assert np.all(np.isfinite(scores)) and gradient.is_batch
        assert names == ["ieee118", "ieee300"]


# ---------------------------------------------------------------------------
# tensio without the extra
# ---------------------------------------------------------------------------


def test_tensio_does_without_the_feature_store_client():
    """Everything but tensio.feature_store imports and runs without the feature store client installed
    (here made unimportable), and tensio.feature_store says which extra it needs."""
    program = """
import sys
sys.modules["energnn_feature_store_client"] = None  # as if it were not installed

import pypowsybl.network as pn
import tensio, tensio.graphs, tensio.reduction, tensio.problem_io
import tensio.training, tensio.training.actor, tensio.training.run_parameters
from tensio import TensioProblem
from tensio.training import TensioProblemBatch, TensioProblemLoader

problem = TensioProblem(pn.create_ieee14())
decision, _ = problem.get_zero_decision()
score, _ = problem.get_score(decision=decision)
problem.get_gradient(decision=decision)
problem.save(path=sys.argv[1])
assert abs(TensioProblem.load(path=sys.argv[1]).get_score(decision=decision)[0] - score) < 1e-9

try:
    import tensio.feature_store
except ImportError as error:
    assert "tensio[feature-store]" in str(error), error
else:
    raise AssertionError("tensio.feature_store imported without its client")
print("done")
"""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        result = subprocess.run([sys.executable, "-c", program, os.path.join(tmp_dir, "instance.zip")],
                                capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0 and result.stdout.strip().endswith("done"), result.stderr[-2000:]

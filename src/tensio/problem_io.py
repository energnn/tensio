# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""A problem instance on disk: one ``.zip`` archive holding, at its root,

* ``metadata.json`` — what the instance is, readable on its own (:func:`read_metadata`): a zip is indexed, so
  this member is read without unpacking the others;
* ``network.biidm`` — the prepared network (binary IIDM by default);
* ``state.pkl`` — the objective, the lever families and the context graph.

The zero decision is not stored: it is re-derived from the context.

The same three files in a plain directory are the unpacked form of the archive, written when the path given
to :func:`write_instance` does not end in ``.zip``. The feature-store client relies on it: it asks for a
directory and zips it itself, which gives the same archive.

Instances written before version 4 (a directory or a zip of ``state.pkl``, a gzipped network and the raw
feature-store ``metadata.json``) are still read.
"""
import datetime
import inspect
import json
import logging
import os
import pickle
import tempfile
from importlib import metadata as importlib_metadata
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile

import pandas as pd
import pypowsybl.network as pn
from energnn.graph import Graph

from .process import (
    FAMILIES,
    ControllableGenerators,
    ControllableSecondaryVoltageControlZones,
    Levers,
    Loss,
    TensioProcess,
)
from .process.objective.levers.preparation import set_missing_regulated_sides

logger = logging.getLogger("tensio")

#: The on-disk format version; an instance written under another one is refused on read, except the earlier
#: ones: version 3, whose content is the same in the former layout, and versions 1 and 2 during their
#: transition (:func:`_upgrade_v1`, :func:`_upgrade_v2`). Version 2 renamed the secondary voltage control
#: family, version 3 added the generator voltage setpoint family, version 4 is the zip archive with a
#: self-describing ``metadata.json``.
CODE_VERSION: int = 4

#: Supported IIDM serialisation formats mapped to their file extension. BIIDM, the most compact and the
#: fastest to read, is the default; JIIDM and XIIDM (the verbose human-readable form) remain as a way out.
#: BIIDM has failed to *load* on real networks with an earlier pypowsybl wheel: check a real instance loads
#: back before building a dataset with it.
_IIDM_EXT: dict[str, str] = {"JIIDM": "jiidm", "BIIDM": "biidm", "XIIDM": "xiidm"}

#: The members of an instance, besides its network file.
METADATA_FILE = "metadata.json"
STATE_FILE = "state.pkl"
#: What ``metadata.json`` declares itself as; its absence marks an instance written before version 4, whose
#: ``metadata.json``, when there is one, is the raw feature-store metadata.
FORMAT_NAME = "tensio-instance"

#: The serialised components of a process, by state key: its attribute name, which is also the key of
#: their ``problem:`` config (the lever families under their ``key``).
COMPONENTS = {"loss": Loss, **{f.key: f for f in FAMILIES}}

#: Where a component is stored in ``state.pkl`` when that differs from its attribute name: the loss keeps the
#: key it was saved under before it was renamed, so the format (and :data:`CODE_VERSION`) is unchanged.
_STATE_KEYS = {"loss": "objective_function"}


# ---- Version 1 compatibility: delete this block and its call in _read_dir once every stored instance has been
# ---- re-uploaded as version 2; a version 1 instance is then refused like any other version.
#: Version 1's name for the secondary voltage control family's state, and its renamed attributes.
_V1_ZONES_KEY = "controllable_rst_zones"
_V1_ZONES_ATTRIBUTES = {"init_rst_zones_factor": "init_svc_zones_factor",
                        "delta_rst_zones_factor": "delta_svc_zones_factor"}
_v1_warned = False


def _upgrade_v1(state: dict, path: str) -> dict:
    """A version 1 *state* under version 2's names."""
    global _v1_warned
    if not _v1_warned:
        _v1_warned = True
        logger.warning("Reading version 1 instance(s) (e.g. %r) through the version 1 compatibility: re-upload "
                       "them as version %d.", path, CODE_VERSION)
    zones = state.pop(_V1_ZONES_KEY)
    state[ControllableSecondaryVoltageControlZones.key] = {_V1_ZONES_ATTRIBUTES.get(name, name): value
                                                           for name, value in zones.items()}
    return state
# ---- end of version 1 compatibility


# ---- Version 2 compatibility: delete this block and its call in _read_dir once every stored instance has been
# ---- re-built as version 3; a version 2 instance is then refused like any other version.
_v2_warned = False


def _upgrade_v2(state: dict, path: str) -> dict:
    """A version 2 *state* as a version 3 one: it has no generator lever, and its context, which lacks the
    generators' hyper-edge set, is rebuilt from the network."""
    global _v2_warned
    if not _v2_warned:
        _v2_warned = True
        logger.warning("Reading version %d instance(s) (e.g. %r) saved before the generator voltage setpoint "
                       "levers: they load with none, their context rebuilt. Re-build them as version %d to "
                       "control generators.", state["meta"]["code_version"], path, CODE_VERSION)
    state[ControllableGenerators.key] = dict(ControllableGenerators(
        df=pd.DataFrame({"target_v": pd.Series(dtype=float), "voltage_regulator_on": pd.Series(dtype=bool),
                         "regulated_bus_id": pd.Series(dtype=str), "voltage_level_id": pd.Series(dtype=str)}
                        ).rename_axis("id")).__dict__)
    state["context"] = None
    return state
# ---- end of version 2 compatibility


def _restore_component(cls: type, state: dict) -> object:
    """Rebuild a component from its saved instance dict, bypassing ``__init__`` so the restore is exact.
    Attributes an older version saved and this one no longer uses are carried along, unread."""
    instance = cls.__new__(cls)
    instance.__dict__.update(state)
    return instance


def _tensio_version() -> str | None:
    try:
        return importlib_metadata.version("tensio")
    except importlib_metadata.PackageNotFoundError:  # run from a source tree that is not installed
        return None


def instance_metadata(*, process: TensioProcess, metadata, iidm_format: str, network_file: str) -> dict:
    """The content of an instance's ``metadata.json``: plain JSON, every key at a fixed place.

    * ``format``, ``code_version``: what the file is and the version of its layout (:data:`CODE_VERSION`);
    * ``tensio_version``, ``created`` (UTC, ISO 8601): what wrote it and when;
    * ``network``: the ``file`` holding the network in the archive and its ``iidm_format``;
    * ``levers``: the number of levers per family;
    * ``problem_metadata``: the feature-store metadata (name, config, shapes, filter tags) when attached,
      else ``null``.
    """
    return {
        "format": FORMAT_NAME,
        "code_version": CODE_VERSION,
        "tensio_version": _tensio_version(),
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "network": {"file": network_file, "iidm_format": iidm_format},
        "levers": {family.key: int(len(family.df)) for family in process.families},
        "problem_metadata": None if metadata is None else dict(metadata),
    }


def write_instance(path: str, *, process: TensioProcess, context: Graph, metadata, iidm_format: str = "BIIDM") -> None:
    """Write an instance at *path*: the ``.zip`` archive when *path* ends in ``.zip``, else its unpacked form,
    a directory (created if absent) holding the same three files.

    :param iidm_format: Network format — ``"BIIDM"`` (default), ``"JIIDM"`` or ``"XIIDM"``.
    :raises ValueError: If *iidm_format* is not one of the supported formats.
    """
    fmt = iidm_format.upper()
    if fmt not in _IIDM_EXT:
        raise ValueError(f"Unsupported iidm_format {iidm_format!r}; expected one of {sorted(_IIDM_EXT)}.")
    path = os.fspath(path)
    network_file = f"network.{_IIDM_EXT[fmt]}"
    description = json.dumps(
        instance_metadata(process=process, metadata=metadata, iidm_format=fmt, network_file=network_file), indent=4)
    state = {
        **{_STATE_KEYS.get(key, key): dict(getattr(process, key).__dict__) for key in COMPONENTS},
        "context": context,
    }

    if not path.lower().endswith(".zip"):
        os.makedirs(path, exist_ok=True)
        process.network.save(os.path.join(path, network_file), format=fmt)
        with open(os.path.join(path, STATE_FILE), "wb") as f:
            pickle.dump(state, f)
        with open(os.path.join(path, METADATA_FILE), "w", encoding="utf-8") as f:
            f.write(description)
        return

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:  # pypowsybl writes a network to a path only
        network_path = os.path.join(tmp_dir, network_file)
        process.network.save(network_path, format=fmt)
        # Written beside the target then moved over it: a save that fails leaves no half-written archive.
        partial = path + ".partial"
        try:
            with ZipFile(partial, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr(METADATA_FILE, description)  # first: also the first bytes of the archive
                archive.write(network_path, network_file)
                archive.writestr(STATE_FILE, pickle.dumps(state))
            os.replace(partial, path)
        finally:
            if os.path.exists(partial):
                os.remove(partial)


def _read_member(path: str, name: str) -> bytes | None:
    """The bytes of the member *name* of the instance at *path* (a zip or a directory), ``None`` when it has
    none. From a zip, only that member is read."""
    if is_zipfile(path):
        with ZipFile(path) as archive:
            return archive.read(name) if name in archive.namelist() else None
    member = os.path.join(path, name)
    if not os.path.exists(member):
        return None
    with open(member, "rb") as f:
        return f.read()


def read_metadata(path: str) -> dict:
    """The ``metadata.json`` of the instance at *path* (:func:`instance_metadata`), without reading its
    network nor its state: from a zip, that one member only.

    For an instance written before version 4, the same keys as far as they are known: ``code_version`` (read
    from its ``state.pkl``), ``network`` and ``problem_metadata``; ``tensio_version``, ``created`` and
    ``levers`` are ``None``.
    """
    path = os.fspath(path)
    raw = _read_member(path, METADATA_FILE)
    description = None if raw is None else json.loads(raw.decode("utf-8"))
    if description is not None and description.get("format") == FORMAT_NAME:
        return description
    state = _read_member(path, STATE_FILE)
    if state is None:
        raise FileNotFoundError(f"No tensio instance at {path!r}: neither {METADATA_FILE} nor {STATE_FILE}.")
    meta = pickle.loads(state)["meta"]
    return {"format": FORMAT_NAME, "code_version": meta["code_version"], "tensio_version": None, "created": None,
            "network": {"file": meta["network_file"], "iidm_format": meta["iidm_format"]}, "levers": None,
            "problem_metadata": description}


def read_instance(path: str) -> tuple[TensioProcess, Graph, object]:
    """``(process, context, metadata)`` of the instance at *path*: the ``.zip`` archive written by
    :func:`write_instance`, or its unpacked directory.

    The feature store's ``download_dataset`` writes each instance as a zip FILE (it downloads with
    ``unzip=False``), so training reads those directly — mirroring ContingencyProblem.load. Because
    ``pn.load`` needs a real filesystem path for the network, a zip is extracted to a temp directory first.
    *metadata* is the feature-store one, ``None`` when the instance carries none.

    :raises ValueError: If the on-disk code version is neither :data:`CODE_VERSION` nor an earlier one
        (3 as it is, 1 and 2 through :func:`_upgrade_v1` and :func:`_upgrade_v2` during their transition).
    """
    path = os.fspath(path)
    if is_zipfile(path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with ZipFile(path) as zf:
                zf.extractall(tmp_dir)
            return _read_dir(tmp_dir)
    return _read_dir(path)


def _read_dir(path: str) -> tuple[TensioProcess, Graph, object]:
    """:func:`read_instance` from an unpacked directory."""
    with open(os.path.join(path, STATE_FILE), "rb") as f:
        state = pickle.load(f)

    description = read_metadata(path)
    raw_metadata = description["problem_metadata"]
    # ``meta`` is what the versions before 4 kept in the state; since then it is in metadata.json.
    meta = state["meta"] = {"code_version": description["code_version"],
                            "iidm_format": description["network"]["iidm_format"],
                            "network_file": description["network"]["file"]}
    if meta["code_version"] in (1, 2):
        if meta["code_version"] == 1:
            state = _upgrade_v1(state, path)
        state = _upgrade_v2(state, path)
    elif meta["code_version"] not in (3, CODE_VERSION):  # version 3: the same content in the former layout
        raise ValueError(
            f"Serialised TensioProblem at {path!r} has code version {meta['code_version']}, expected {CODE_VERSION}."
        )

    network = pn.load(os.path.join(path, meta["network_file"]))
    # TODO: remove once pypowsybl reads a ratio tap changer without a regulated side again (1.17.0 per-unit regression).
    set_missing_regulated_sides(network)  # instances prepared before this step was part of the preparation
    components = {key: _restore_component(cls, state[_STATE_KEYS.get(key, key)]) for key, cls in COMPONENTS.items()}
    zones = components[ControllableSecondaryVoltageControlZones.key]
    if not hasattr(zones, "pilot_nominal_v"):  # instances saved before it was stored
        zones.pilot_nominal_v = zones.nominal_voltages(network)
    process = TensioProcess(network=network, loss=components["loss"],
                            levers=Levers.from_families(*(components[family.key] for family in FAMILIES)))
    # Instances saved before context persistence do not carry this key. Rebuild only for those legacy
    # instances; current instances retain the graph exactly as it was produced at build time.
    context = state.get("context")
    if context is None:
        if meta["code_version"] in (3, CODE_VERSION):
            logger.warning("Serialised TensioProblem has no saved context; rebuilding it from the network.")
        context = process.extract_context()

    metadata = None
    if raw_metadata is not None:
        from energnn_feature_store_client import ProblemMetadata

        raw = raw_metadata
        known = inspect.signature(ProblemMetadata.__init__).parameters
        metadata = ProblemMetadata(**{k: v for k, v in raw.items() if k in known})
        metadata.update({k: v for k, v in raw.items() if k not in known})
    return process, context, metadata

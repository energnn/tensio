# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""A problem instance on disk: the prepared network as a gzipped IIDM file, a ``state.pkl`` holding the
objective, the lever families and the context graph, and the feature-store ``metadata.json`` when attached.
The zero decision is not stored: it is re-derived from the context."""
import inspect
import json
import logging
import os
import pickle
import tempfile
from zipfile import ZipFile, is_zipfile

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

#: The on-disk format version; an instance written under another one is refused on read, except versions 1
#: and 2 during their transition (:func:`_upgrade_v1`, :func:`_upgrade_v2`). Version 2 renamed the secondary
#: voltage control family, version 3 added the generator voltage setpoint family.
CODE_VERSION: int = 3

#: Supported IIDM serialisation formats mapped to their file extension. JIIDM is the default: BIIDM is
#: more compact but has failed to *load* on real networks in this wheel (see the BIIDM-unsafe note), and
#: XIIDM is the verbose human-readable form. All three are gzipped (pypowsybl compresses on the .gz
#: extension and auto-detects it on read).
_IIDM_EXT: dict[str, str] = {"JIIDM": "jiidm", "BIIDM": "biidm", "XIIDM": "xiidm"}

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


def write_instance(path: str, *, process: TensioProcess, context: Graph, metadata, iidm_format: str = "JIIDM") -> None:
    """Write an instance into the directory *path* (created if absent).

    :param iidm_format: Network format — ``"JIIDM"`` (default), ``"BIIDM"`` or ``"XIIDM"``. JIIDM is
        recommended: BIIDM is more compact but has failed to *load* on real networks in this wheel.
    :raises ValueError: If *iidm_format* is not one of the supported formats.
    """
    fmt = iidm_format.upper()
    if fmt not in _IIDM_EXT:
        raise ValueError(f"Unsupported iidm_format {iidm_format!r}; expected one of {sorted(_IIDM_EXT)}.")

    os.makedirs(path, exist_ok=True)
    network_file = f"network.{_IIDM_EXT[fmt]}.gz"
    process.network.save(os.path.join(path, network_file), format=fmt)

    state = {
        "meta": {"code_version": CODE_VERSION, "iidm_format": fmt, "network_file": network_file},
        **{_STATE_KEYS.get(key, key): dict(getattr(process, key).__dict__) for key in COMPONENTS},
        "context": context,
    }
    with open(os.path.join(path, "state.pkl"), "wb") as f:
        pickle.dump(state, f)

    # Self-describing instance: mirror the feature-store metadata into the directory when attached,
    # so a standalone read restores it (register_instance also uploads it as a separate payload).
    if metadata is not None:
        with open(os.path.join(path, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(dict(metadata), f, indent=4)


def read_instance(path: str) -> tuple[TensioProcess, Graph, object]:
    """``(process, context, metadata)`` of the instance at *path*: a directory written by
    :func:`write_instance`, or a ``.zip`` of its contents.

    The feature store's ``download_dataset`` writes each instance as a zip FILE (it downloads with
    ``unzip=False``), so training reads those directly — mirroring ContingencyProblem.load. Because
    ``pn.load`` needs a real filesystem path for the network, a zip is extracted to a temp directory first.
    *metadata* is ``None`` when the instance carries none.

    :raises ValueError: If the on-disk code version is neither :data:`CODE_VERSION` nor 1 or 2 (read through
        :func:`_upgrade_v1` and :func:`_upgrade_v2` during their transition).
    """
    if is_zipfile(path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with ZipFile(path) as zf:
                zf.extractall(tmp_dir)
            return _read_dir(tmp_dir)
    return _read_dir(path)


def _read_dir(path: str) -> tuple[TensioProcess, Graph, object]:
    """:func:`read_instance` from an unpacked directory."""
    with open(os.path.join(path, "state.pkl"), "rb") as f:
        state = pickle.load(f)

    meta = state["meta"]
    if meta["code_version"] in (1, 2):
        if meta["code_version"] == 1:
            state = _upgrade_v1(state, path)
        state = _upgrade_v2(state, path)
    elif meta["code_version"] != CODE_VERSION:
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
        if meta["code_version"] == CODE_VERSION:
            logger.warning("Serialised TensioProblem has no saved context; rebuilding it from the network.")
        context = process.extract_context()

    metadata = None
    metadata_path = os.path.join(path, "metadata.json")
    if os.path.exists(metadata_path):
        from energnn_feature_store_client import ProblemMetadata

        with open(metadata_path, encoding="utf-8") as f:
            raw = json.load(f)
        known = inspect.signature(ProblemMetadata.__init__).parameters
        metadata = ProblemMetadata(**{k: v for k, v in raw.items() if k in known})
        metadata.update({k: v for k, v in raw.items() if k not in known})
    return process, context, metadata

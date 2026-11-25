# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""The Ray actor hosting one problem (and its pypowsybl GraalVM isolate) in a batch, with its options."""
import logging

import ray

from ..problem import TensioProblem
from .sources import InitResult

logger = logging.getLogger("tensio")


def parse_log_level(name: str, default: int) -> int:
    """Map a level NAME ('CRITICAL', 'WARNING', 'DEBUG', ...) to a logging level int; ``OFF``/``NONE``
    fully suppress. Falls back to *default* for anything unrecognised."""
    key = str(name).strip().upper()
    if key in ("OFF", "NONE"):
        return logging.CRITICAL + 1
    return getattr(logging, key, default)


def pypowsybl_ray_actor_options(
    *, pypowsybl_xmx_gb: float, non_pypowsybl_memory_gb: float
) -> dict:
    """Build Ray options for one actor hosting a pypowsybl GraalVM isolate.

    ``GRAALVM_OPTIONS`` is consumed while pypowsybl creates its isolate, so it must be present in the
    Ray worker before that worker imports pypowsybl. Ray's ``memory`` is a scheduling reservation, not a
    process hard limit: reserve the GraalVM heap plus Python, Ray, NumPy and native powsybl/C++ overhead.
    """
    if pypowsybl_xmx_gb <= 0:
        raise ValueError(f"pypowsybl_xmx_gb must be positive, got {pypowsybl_xmx_gb!r}")
    if non_pypowsybl_memory_gb < 0:
        raise ValueError(
            "non_pypowsybl_memory_gb must be non-negative, "
            f"got {non_pypowsybl_memory_gb!r}"
        )
    xmx = f"{pypowsybl_xmx_gb:g}G"
    reserved_bytes = int((pypowsybl_xmx_gb + non_pypowsybl_memory_gb) * 1024**3)
    return {
        "memory": reserved_bytes,
        "runtime_env": {"env_vars": {"GRAALVM_OPTIONS": f"-Xmx{xmx}"}},
    }


@ray.remote(num_cpus=1, memory=1 * 1024 * 1024 * 1024)
class TensioProblemRay(TensioProblem):
    """Remote Ray actor wrapping a :class:`~tensio.problem.TensioProblem`.

    Created empty with ``TensioProblemRay.remote()``, then loaded with :meth:`initialize` before any oracle
    method is called.
    """

    def __init__(self):
        TensioProblem.__init__(self, process=None, context=None, zero_decision=None)  # initialize() loads it

    def configure_logging(self, *, olf_log_level: str = "WARNING", tensio_log_level: str = "INFO") -> None:
        """Set the OLF (``powsybl``) and tensio logger levels in THIS actor's process.

        Logging config does not cross the Ray process boundary, so the driver setting levels has no effect
        on the load-flow / descent logs emitted here — this must run in the actor. Call once per env after
        creation. Levels are names ('CRITICAL', 'WARNING', ...); OFF/NONE fully suppress.
        """
        logging.getLogger("powsybl").setLevel(parse_log_level(olf_log_level, logging.WARNING))
        logging.getLogger("tensio").setLevel(parse_log_level(tensio_log_level, logging.INFO))

    def initialize(self, *, source, jit_pad_shapes: dict | None = None) -> InitResult:
        """Load this actor's problem from *source* (a :mod:`tensio.training.sources` source: raw files, a saved
        instance or a feature-store download). A failure is returned, not raised, so the batch can drop this member
        and keep the others. A diverged member yields a retreat gradient toward the zero decision instead of
        raising (:meth:`~tensio.process.TensioProcess.get_gradient`), so batch.get_gradient never crashes on it.
        *jit_pad_shapes* are the dataset-wide padding targets of the gradient's jits (compile once)."""
        try:
            problem = source.load(self)
        except Exception as e:
            logger.exception("actor failed to load '%s': %s", source.label, e)
            return InitResult(False, source.label, type(e).__name__, str(e))
        self.process = problem.process
        self.process.jit_pad_shapes = jit_pad_shapes
        self.context = problem.context
        self.zero_decision = problem.zero_decision
        return InitResult(True, source.label)

    def feature_store_client(self, feature_store_cfg):
        """This actor's feature-store client, built once from its config: a client is not sent across Ray."""
        if getattr(self, "_fs_client", None) is None:
            import hydra
            self._fs_client = hydra.utils.instantiate(feature_store_cfg)
        return self._fs_client

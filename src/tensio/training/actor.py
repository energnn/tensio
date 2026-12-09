# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#

"""The Ray actor hosting one problem (and its pypowsybl GraalVM isolate) in a batch, with its options, and the
pool of such actors the batches take theirs from."""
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
        on the load-flow / descent logs emitted here — this must run in the actor. Call once per actor after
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


class TensioActorPool:
    """A pool of :class:`TensioProblemRay` actors, all of the same size, created with the pool::

        actor_pool = TensioActorPool(memory_per_actor_gb=0.5, max_actors=8)

    A batch takes one actor per member from the pool it is given, and a loader gives its pool to every batch it
    yields. Loaders given the same pool share its actors, a train and a validation loader for instance, instead
    of each holding its own. A batch is then to be used before the next one is asked for, whichever loader it
    comes from: the next one loads its own members into the same actors.

    :param cpus_per_actor: CPUs Ray reserves for each actor.
    :param memory_per_actor_gb: Memory Ray reserves for each actor, in GiB. It is a scheduling reservation, not
        a limit: an actor starts only where that much is unreserved, and nothing stops it from using more.
    :param max_actors: Number of actors of the pool: the largest batch it can host.
    :param pypowsybl_xmx_gb: Largest heap of each actor's pypowsybl (GraalVM) isolate, in GiB, at most
        ``memory_per_actor_gb``: it sets ``GRAALVM_OPTIONS`` in the actor's environment, where pypowsybl reads it
        as it creates its isolate. ``None``: pypowsybl's default.
    :param env_vars: Environment variables of each actor's process, e.g. ``{"JAX_ENABLE_X64": "1"}``.
    :raises ValueError: If a size is not positive (the CPUs may be 0), or if the heap exceeds the memory.
    """

    def __init__(self, cpus_per_actor: float = 1, memory_per_actor_gb: float = 1.0, max_actors: int = 1, *,
                 pypowsybl_xmx_gb: float | None = None, env_vars: dict[str, str] | None = None):
        if cpus_per_actor < 0:
            raise ValueError(f"cpus_per_actor must be non-negative, got {cpus_per_actor!r}")
        if memory_per_actor_gb <= 0:
            raise ValueError(f"memory_per_actor_gb must be positive, got {memory_per_actor_gb!r}")
        if max_actors < 1:
            raise ValueError(f"max_actors must be at least 1, got {max_actors!r}")
        if pypowsybl_xmx_gb is not None and not 0 < pypowsybl_xmx_gb <= memory_per_actor_gb:
            raise ValueError(f"pypowsybl_xmx_gb must be positive and at most memory_per_actor_gb "
                             f"({memory_per_actor_gb!r}), got {pypowsybl_xmx_gb!r}")
        self.cpus_per_actor = cpus_per_actor
        self.memory_per_actor_gb = memory_per_actor_gb
        self.max_actors = max_actors
        self.pypowsybl_xmx_gb = pypowsybl_xmx_gb
        self.env_vars = dict(env_vars or {})
        #: The actors of the pool, ``max_actors`` of them.
        self.actors = [TensioProblemRay.options(**self._ray_options()).remote() for _ in range(max_actors)]

    def _ray_options(self) -> dict:
        """The Ray options each actor of the pool is created with."""
        options = {"num_cpus": self.cpus_per_actor, "memory": int(self.memory_per_actor_gb * 1024**3)}
        env_vars = dict(self.env_vars)
        if self.pypowsybl_xmx_gb is not None:
            # In megabytes: pypowsybl fails to parse a fractional size such as -Xmx0.5G.
            env_vars["GRAALVM_OPTIONS"] = f"-Xmx{int(self.pypowsybl_xmx_gb * 1024)}m"
        if env_vars:
            options["runtime_env"] = {"env_vars": env_vars}
        return options

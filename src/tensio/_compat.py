# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Runtime compatibility shims for the entrypoints."""

import sys


def patch_hydra_argparse_py314() -> None:
    """Work around facebookresearch/hydra#3121 on Python 3.14+.

    Hydra 1.3.2 (its latest release) passes a non-str ``help`` object (``LazyCompletionHelp``) to
    ``argparse.add_argument`` for ``--shell-completion``. Python 3.14's argparse evaluates ``'%' in help``
    unconditionally, which raises ``TypeError`` on a non-iterable and kills every ``@hydra.main`` program
    before it reads any config. Coerce a non-str ``help`` to ``str`` at ``add_argument`` time (coercion is
    universally safe — ``help`` is meant to be a string). No-op below Python 3.14, and idempotent.
    """
    if sys.version_info < (3, 14):
        return
    import argparse

    container = argparse._ActionsContainer
    if getattr(container.add_argument, "_tensio_py314_patched", False):
        return
    original = container.add_argument

    def add_argument(self, *args, **kwargs):
        help_text = kwargs.get("help")
        if help_text is not None and not isinstance(help_text, str):
            kwargs["help"] = str(help_text)
        return original(self, *args, **kwargs)

    add_argument._tensio_py314_patched = True
    container.add_argument = add_argument

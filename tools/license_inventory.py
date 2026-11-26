# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Check the dependency licenses listed by pip-licenses.

Reads the JSON written by ``pip-licenses --format=json`` and prints one GitHub Actions annotation per finding:
an error for a GPL, AGPL, BSD-4-Clause or CC-BY-NC license, a warning for a package without a declared license.
LGPL does not match. A dual license (``OR``) that includes one of these, or the GPL Classpath exception, fails on
purpose: both need a human decision. Exits 1 if any error was printed.

Usage: python tools/license_inventory.py licenses.json
"""

import json
import re
import sys

PROHIBITED = re.compile(
    r"(?<![\w.-])(A?GPL(v?[23](\.0)?\+?|-[23]\.0(-only|-or-later)?)?|BSD-4-Clause\S*|CC-BY-NC\S*)(?![\w.-])"
    r"|GNU (Affero )?General Public License",
    re.IGNORECASE,
)


def main(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        packages = json.load(f)
    failed = False
    for pkg in packages:
        # Only the first line is read, so a GPL text after a copyright line passes. Read the whole field if a
        # dependency declares its license that way.
        license_ = pkg["License"].partition("\n")[0]
        if license_ == "UNKNOWN":
            print(f"::warning::{pkg['Name']} {pkg['Version']}: no declared license")
        elif PROHIBITED.search(license_):
            print(f"::error::{pkg['Name']} {pkg['Version']}: prohibited license: {license_}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

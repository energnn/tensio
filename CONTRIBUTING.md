# Contributing to tensio

This page explains how to set up the project, check a change and submit it.

## Development Setup

tensio needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/energnn/tensio.git
cd tensio
uv sync
```

`uv sync` installs the package and the development tools (pytest, ruff) in `.venv`.

## Tests

Run the test suite with the Python of the virtual environment:

```bash
.venv/bin/python -m pytest
```

Use `.venv/bin/python` rather than `uv run`: under `uv run`, Ray rebuilds the environment in every worker.
To run a single file while you work, pass its path, for example `.venv/bin/python -m pytest tests/test_process.py`.

## Lint

```bash
.venv/bin/ruff check .
```

## Pull Requests

- For a large change, open an issue first to agree on the approach.
- Add or update the tests that cover the change.
- Fill in the pull request template.
- Update `CHANGELOG.md` when users can see the change.

## License Header

tensio is distributed under the Mozilla Public License 2.0 (MPL-2.0). See the [LICENSE](LICENSE) file.

Each new Python file starts with the license header used in the existing files, with the current year:

```python
# Copyright (c) <year>, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
```

## Developer Certificate of Origin

Every commit must be signed off. The `Signed-off-by` line gives the name and email of the commit author, and states that you agree to the [Developer Certificate of Origin](https://developercertificate.org).

Sign off a commit with `-s`:

```bash
git commit -s
```

To sign off the commits already on your branch, rebase it, then push it again with `git push --force-with-lease`:

```bash
git rebase --signoff origin/main
```

## Reporting Bugs and Requesting Features

Search the [existing issues](https://github.com/energnn/tensio/issues) first. Then [open an issue](https://github.com/energnn/tensio/issues/new/choose) with one of the templates.

## Security

Do not report a security vulnerability in a public issue. Follow the [security policy](SECURITY.md).

## Code of Conduct

Everyone taking part in this project follows the [code of conduct](CODE_OF_CONDUCT.md).

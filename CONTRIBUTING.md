# Contributing to lossaudit

Thanks for your interest. Bug reports, a loss that lossaudit judges wrongly, measurements of further libraries,
documentation fixes and code are all welcome. By taking part you agree to follow the
[code of conduct](https://github.com/Andreas-Hum/lossaudit/blob/main/CODE_OF_CONDUCT.md).

## Reporting bugs and asking for features

Open an issue with the matching form. For a bug, include the versions of Python, PyTorch and lossaudit (the first
line of `python -m lossaudit` prints the last two), the smallest code that shows the problem and the full output or
error. Security problems go through the private process in
[SECURITY.md](https://github.com/Andreas-Hum/lossaudit/blob/main/SECURITY.md), not a public issue.

## Development setup

Everything, including the tests, runs on a CPU:

```sh
git clone https://github.com/Andreas-Hum/lossaudit && cd lossaudit
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

The tests take about a minute and a half on one core and need no network connection. One of them runs only when
timm is installed.

To run ruff on every commit, install the hooks once with `pip install pre-commit && pre-commit install`.

## Pull requests

- Keep a pull request to one change, and describe what it changes and why.
- Add or update tests. A new check or fix is tested against a closed form or a value worked out by hand (see
  `tests/test_lossaudit.py`), not against the checker's own output.
- A call enters the table of `lossaudit.scan` together with its row in the audit: the scan reports a call because
  `audit/audit.py` measured that it changes the decision, and a test compares the two.
- Run `ruff check .`, `ruff format --check .`, `mypy` and `pytest` before pushing. CI runs the linter and the type
  checker, the tests on the oldest and the newest supported versions of Python and PyTorch, and a build of the
  package that is then installed from its wheel and run.
- Update the README and `CHANGELOG.md` when behaviour or options change.

## Two rules that keep the numbers honest

- **A number in the README comes from a saved output.** The examples print every number they report, and their outputs
  are saved under `examples/output/`. The study writes run files and a report, `docs/figure.py` writes
  `docs/figure.txt`, `audit/audit.py` writes `audit/README.md`, and `survey/survey.py` writes `survey/README.md` and
  `survey/results.json`. Run the script again and commit its output with the change; never type a result by hand. When
  an example measures a library, record the installed version next to the numbers, as the README does.
- **The registered files of a study are never edited.** A study under `studies/` writes down its predictions and
  their bounds before the test data is evaluated, and records the sha256 hashes of those files (`hashes.txt` and
  `registration/hashes.txt`). They stay byte for byte as registered, which is why `studies/` is excluded from the
  formatter. A correction or a follow-up is a new file or a new study, not an edit.

## Coding guidelines

- Avoid new dependencies. The package depends on PyTorch alone. A library that an example measures is imported
  inside that example and skipped when it is not installed.
- Keep it simple: plain functions, and names that say what a quantity is.
- A bug fix comes with a test that fails before the fix and passes after it.
- Follow the existing code: `ruff format` decides the layout (line length 120).
- Measure before claiming, and state the limits. The "Limits" section of the README is part of the result.

## Releases

A release is made in two steps:

1. Write the new version into `pyproject.toml`, `src/lossaudit/__init__.py`, `CITATION.cff` (with the date) and
   the BibTeX entry in the README, and give its changes a heading in `CHANGELOG.md`. A test fails while these
   disagree.
2. Publish a release on GitHub whose tag is `v` followed by the version, such as `v0.1.0`.

Publishing the release starts the Publish workflow. It runs the checks of CI on the tag and uploads the package
that they built and installed to the Python package index. The upload uses trusted publishing, so no password or
token is stored in the repository. If the tag and the version of the package differ, nothing is uploaded. The
index accepts a version only once, so a mistake in a release is corrected with a new version.

"""Checks of the files that a release is made from: the version, the README as the page of the package, and the
counts that the README and the page of the survey take from the survey's saved results."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

import lossaudit

ROOT = Path(__file__).resolve().parents[1]


def test_the_version_is_the_same_everywhere():
    version = re.escape(lossaudit.__version__)
    lines = {
        "pyproject.toml": rf'version = "{version}"',
        "README.md": r"  version = \{" + version + r"\},",  # the BibTeX entry
        "CITATION.cff": rf"version: {version}",
        "CHANGELOG.md": rf"## {version}( \(.+\))?",  # the changelog has an entry for this version
    }
    assert (ROOT / "pyproject.toml").is_file()
    for name, line in lines.items():
        path = ROOT / name
        if path.is_file():  # a source distribution holds the tests without every file of the repository
            text = path.read_text(encoding="utf-8")
            assert re.search(rf"^{line}$", text, flags=re.MULTILINE), f"{name} does not give {lossaudit.__version__}"


def test_the_readme_links_work_outside_the_repository():
    # The README is also the page of the package on the Python package index, where a link or a picture that is
    # given relative to the repository leads nowhere.
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # code blocks
    text = re.sub(r"`[^`\n]*`", "", text)  # code in a line
    targets = re.findall(r"\]\(([^)\s]+)", text)
    targets += re.findall(r'\b(?:src|srcset|href)="([^"]+)"', text)
    targets += re.findall(r"^\[[^\]]+\]:\s*(\S+)", text, flags=re.MULTILINE)
    assert len(targets) > 10, "the patterns no longer find the links"
    relative = [target for target in targets if not target.startswith(("https://", "#"))]
    assert relative == []


def survey_results():
    file = ROOT / "survey" / "results.json"
    if not file.is_file():  # a source distribution holds the tests without every file of the repository
        pytest.skip("this copy does not hold the survey")
    return json.loads(file.read_text(encoding="utf-8"))


def test_the_readme_gives_the_counts_of_the_survey():
    results = survey_results()
    every, pytorch = results["together"]["every search"], results["together"]["PyTorch"]
    sets, check = every["sets both"], results["checks"]["the scan: sets both"]
    sentences = [
        f"{sets['files']} files in {sets['repositories']} repositories set a class weight and a label smoothing",
        f"code search returned on {results['dates']} for the losses it knows",
        f"Of {every['files']} files, {every['passes both']['files']} hold a call that passes a class weight",
        f"in {sets['files']} files of {sets['repositories']} repositories both are set where the call is written",
        f"{pytorch['sets both']['files']} of these files come from the search for PyTorch's",
        f"Of {check['read']} such calls drawn at random and read one by one, {check['agree']} are as the scan says",
    ]
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for sentence in sentences:
        assert sentence in readme, f"the README does not say: {sentence}"
    # ... and its section on the survey gives no number besides these
    section = readme.split("## How common it is in public code")[1].split("## ")[0]
    assert set(re.findall(r"\d+", section)) <= set(re.findall(r"\d+", " ".join(sentences)))


def test_the_page_of_the_survey_is_what_its_script_writes():
    results = survey_results()
    spec = importlib.util.spec_from_file_location("survey", ROOT / "survey" / "survey.py")
    assert spec is not None and spec.loader is not None
    survey = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(survey)
    assert (ROOT / "survey" / "README.md").read_text(encoding="utf-8") == survey.page(results)

    # The counts of the checks are those of the verdicts.  The key of a call has two colons (a file, a cell and a
    # line) and stands in one of the first two rows; the key of a file and a loss has one and stands in the third.
    validation = json.loads((ROOT / "survey" / "validation.json").read_text(encoding="utf-8"))
    assert results["notes"] == validation["notes"]
    calls, pairs = list(results["checks"].values())[:2], list(results["checks"].values())[2:]
    for rows, colons in ((calls, 2), (pairs, 1)):
        verdicts = [verdict for key, verdict in validation["verdicts"].items() if key.count(":") == colons]
        assert len(verdicts) == sum(row["read"] for row in rows)
        assert verdicts.count(survey.RIGHT) == sum(row["agree"] for row in rows)
        assert len(verdicts) - verdicts.count(survey.RIGHT) == sum(sum(row["found"].values()) for row in rows)

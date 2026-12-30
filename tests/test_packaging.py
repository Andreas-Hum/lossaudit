"""Checks of the files that a release is made from: the version, and the README as the page of the package."""

import re
from pathlib import Path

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

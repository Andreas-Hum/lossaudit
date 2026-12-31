"""How often do public projects pass a class weight and label smoothing to the same loss?  A survey of public
code on GitHub with `lossaudit.scan`, behind `survey/README.md`.

    python survey/survey.py search     ask GitHub's code search for the candidate files (about 10 requests a minute)
    python survey/survey.py fetch      download each candidate at the commit that the search indexed
    python survey/survey.py report     scan the files, count, and write survey/README.md and survey/results.json
    python survey/survey.py page       write the page again from results.json and the notes of validation.json

`search` needs the GitHub command-line tool `gh`, signed in, because the code search does not answer anonymous
requests.  The lists of files and the files themselves are kept in `survey/data/`, which is not part of the
repository: the page and results.json hold counts only and name no project.  Nothing that is downloaded is imported
or run.  The files are read as text and parsed, by `lossaudit.scan` and by the plain text match below.

The rules, fixed before the survey was run
------------------------------------------
Candidates.  Each search in SEARCHES is run for Python files and for notebooks.  The code search covers the default
branch of public repositories and files below 384 KB, and returns at most 1000 results for one request, so a search
is split by file size until every part is read to its end.  A part is asked again, up to three times, when the
search calls its own answer incomplete or returns fewer than 98 in 100 of the files that it reports, and what any
of the answers holds is kept.  A candidate is a file (a repository and a path) that a search returns.  The files of
this repository are left out.

Reading.  A candidate is downloaded at the commit that the search indexed and kept only when its git hash is the
one the search gave.  `lossaudit.scan` reads it with `every=True`.  In the row of a search only calls of the
library that the search was made for are counted.

Counts.  A file *has a call* when the scan finds a call of a listed loss of that library in it; it *passes both*
when a call has a weight and a smoothing of which neither is switched off; it *sets both* when the smoothing of a
call is a number above zero and its weight is a value where the call is written.  Between the two stand the calls
with a set weight whose smoothing is read from a name to which the same file gives a default, above zero or zero.
Every count is given for files, for distinct file contents (a file copied into several repositories has one
content), for repositories, and for repositories that are not forks.

Checks on the scan.  (1) Of the calls that the scan reports as setting both, and of those that it reports as
passing both with something left open, SAMPLE are drawn at random with a fixed seed and read one by one in their
files.  (2) Every file is also read by a plain text match that knows nothing of imports or values: it takes each
`Name(` of a listed loss that is not a definition and looks for the weight and the smoothing by name up to the
closing parenthesis.  The pairs of a file and a loss that the text match has and the scan has not are counted, and
SAMPLE of them are read in the same way.  The verdicts are kept in `survey/validation.json`, one for each call.

Proportion.  For PyTorch the page also gives the number of files that the code search reports for the phrase
`CrossEntropyLoss(weight` alone.  That number is GitHub's estimate and changes between requests, so it is asked
three times and given as a range.

What was seen before the rules were fixed.  While the script was written it was tried on two parts of what it now
reads in full: the search for `SoftBCEWithLogitsLoss` (343 files) and the PyTorch search among files of 6000 to
6400 bytes (114 files).  The scan was corrected on what the first of them showed: a default from `kwargs.get` had
been read as a value.  The numbers of results that the code search reports had also been looked at for other
phrasings.  The function `cross_entropy` and calls that name `label_smoothing` first have no search of their own,
to keep the number of requests small; the page names this as a limit.

What was changed after the run.  Only how the page reports: the paragraph on the checks says what was asked of
each call, a table gives what the reading found for the calls that are not as the scan says, a cell names the
repositories that are not forks only when a search returns forks, and the step `page` was added.  The searches,
the downloads, the counts and the draw are as they were run.
"""

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from lossaudit.scan import LOSSES, scan_source

HERE = Path(__file__).resolve().parent
OWN = "Andreas-Hum/lossaudit"  # the files of this repository are left out

LANGUAGES = {"Python": "language:Python", "notebooks": 'language:"Jupyter Notebook"'}

# name -> (the libraries whose calls are counted, the terms of the search)
SEARCHES = {
    "pytorch": (("PyTorch",), '"CrossEntropyLoss(weight" label_smoothing'),
    "keras-categorical": (("Keras",), "CategoricalFocalCrossentropy label_smoothing"),
    "keras-binary": (("Keras",), "BinaryFocalCrossentropy apply_class_balancing label_smoothing"),
    "timm": (("timm",), "BinaryCrossEntropy pos_weight timm"),
    "timm-factory": (("timm",), "create_classification_loss pos_weight"),
    "monai": (("MONAI",), "DiceCELoss label_smoothing"),
    "smp": (("segmentation_models_pytorch", "pytorch_toolbelt"), "SoftBCEWithLogitsLoss smooth_factor pos_weight"),
    "mmpretrain-class": (("mmpretrain",), "LabelSmoothLoss class_weight"),
    "mmpretrain-label": (("mmpretrain",), "LabelSmoothLoss pos_weight"),
}
COUNTED = '"CrossEntropyLoss(weight"'  # asked for its number of results only

LARGEST = 400_000  # bytes; the code search indexes files below 384 KB
SPLIT_ABOVE = 900  # a range of sizes for which the search reports more files than this is split at once
PER_PAGE, PAGES = 100, 10  # the search returns at most 1000 results, 100 to a page
PAUSE = 6.5  # seconds between two requests to the code search (its limit is 10 a minute)
ASKED, WANTED = 3, 0.98  # a range of sizes is asked up to 3 times while it returns under 98 in 100 of what it reports
SAMPLE, SEED = 60, 0
RIGHT = "as the scan says"  # the verdict of a reading that agrees with the scan

# what a call fixes, from the most to the least; a file and a repository are named after their first
KINDS = (
    "sets both where the call is written",
    "a set weight, and a smoothing that is above zero by the file's default",
    "a set weight, and a smoothing that is zero by the file's default",
    "the weight or the smoothing is left open",
)

_last_request = 0.0


# ------------------------------------------------------------------------------------------- search


def ask(query, page=1, per_page=PER_PAGE):
    """One request to the code search.  Waits and asks again when it is refused."""
    global _last_request
    for attempt in range(8):
        wait = PAUSE - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        command = ["gh", "api", "-X", "GET", "search/code", "-f", f"q={query}", "-f", f"per_page={per_page}"]
        done = subprocess.run([*command, "-f", f"page={page}"], capture_output=True, text=True)
        if done.returncode == 0:
            try:
                return json.loads(done.stdout)
            except ValueError:
                pass
        if "HTTP 422" in done.stderr:
            raise SystemExit(f"the code search does not take this request: {query}\n{done.stderr}")
        print(f"    refused ({done.stderr.strip()[:120]!r}); waiting {60 * (attempt + 1)} s", flush=True)
        time.sleep(60 * (attempt + 1))
    raise SystemExit(f"the code search did not answer: {query}")


def pages(query, first):
    """Every page of one request: the results, the largest number of results that a page reports, whether the search
    called a page incomplete, and whether the last page that can be asked for still held results.

    A page can come back a little short before the last one, so the pages are read until one is empty, or until a
    short one when the search has by then returned as many results as it reports.
    """
    items = list(first["items"])
    reported = first["total_count"]
    incomplete = bool(first["incomplete_results"])
    page, last = 1, first
    while last["items"] and page < PAGES and not (len(last["items"]) < PER_PAGE and len(items) >= reported):
        page += 1
        last = ask(query, page)
        items.extend(last["items"])
        reported = max(reported, last["total_count"])
        incomplete = incomplete or bool(last["incomplete_results"])
    return items, reported, incomplete, page == PAGES and bool(last["items"])


def enumerate_search(query, low, high, hits, ranges):
    """Every result of `query` among the files of `low` to `high` bytes.

    The number of results that the search reports is an estimate and changes from one request to the next.  A range
    of sizes that reports more than SPLIT_ABOVE results, or still holds results on its last page, may hold more than
    the search returns, and is split.  A range is asked again, up to ASKED times, when the search calls its answer
    incomplete or returns fewer than WANTED of the results that it reports; what any of the answers holds is kept.
    """
    ranged = f"{query} size:{low}..{high}"
    first = ask(ranged)
    split = first["total_count"] > SPLIT_ABOVE
    found, reported, incomplete, asked = {}, first["total_count"], False, 0
    while not split or high == low:
        items, counted, unfinished, more = pages(ranged, first)
        reported = max(reported, counted)
        asked += 1
        incomplete = incomplete or unfinished
        for item in items:
            found[(item["repository"]["full_name"], item["path"])] = {
                "repository": item["repository"]["full_name"],
                "fork": bool(item["repository"].get("fork")),
                "path": item["path"],
                "blob": item["sha"],
                "commit": item["html_url"].split("/blob/", 1)[1].split("/", 1)[0],
            }
        split = split or more
        if (more and high > low) or asked == ASKED or not (unfinished or len(found) < WANTED * reported):
            break
        first = ask(ranged)
    if split and high > low:
        middle = (low + high) // 2
        enumerate_search(query, low, middle, hits, ranges)
        enumerate_search(query, middle + 1, high, hits, ranges)
        return
    ranges.append(
        {
            "low": low,
            "high": high,
            "reported": reported,
            "returned": len(found),
            "asked": asked,
            "incomplete": incomplete,
            "cut off": split,
        }
    )
    print(f"    {low:>7}..{high:<7} reported {reported:>5}  returned {len(found):>5}  asked {asked}", flush=True)
    hits.extend(found.values())


def count_phrase(data):
    """Ask once more how many files the search reports for the phrase alone, and keep every answer."""
    file = data / "counted.json"
    counted = json.loads(file.read_text()) if file.exists() else {language: [] for language in LANGUAGES}
    for language, qualifier in LANGUAGES.items():
        answer = ask(f"{COUNTED} {qualifier}", per_page=1)
        counted[language].append([answer["total_count"], bool(answer["incomplete_results"])])
    file.write_text(json.dumps(counted))


def search(data, only, low, high):
    data.mkdir(parents=True, exist_ok=True)
    names = [name for name in SEARCHES if not only or name in only]
    for number, name in enumerate(names):
        if not only and number in (0, len(names) // 2):
            count_phrase(data)
        for language, qualifier in LANGUAGES.items():
            target = data / f"hits-{name}-{language}.json"
            if target.exists():
                continue
            print(f"search: {name}, {language}", flush=True)
            hits, ranges = [], []
            started = time.strftime("%Y-%m-%d", time.gmtime())
            enumerate_search(f"{SEARCHES[name][1]} {qualifier}", low, high, hits, ranges)
            unique = {(hit["repository"], hit["path"]): hit for hit in hits if hit["repository"] != OWN}
            record = {"search": name, "language": language, "date": started, "ranges": ranges}
            record["hits"] = sorted(unique.values(), key=lambda hit: (hit["repository"], hit["path"]))
            target.write_text(json.dumps(record, indent=1))
            print(f"  {len(record['hits'])} files", flush=True)
    if not only:
        count_phrase(data)


# ------------------------------------------------------------------------------------------- fetch


def git_hash(content):
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download(hit, files):
    target = files / hit["blob"]
    if target.exists():
        return "kept"
    url = f"https://raw.githubusercontent.com/{hit['repository']}/{hit['commit']}/{urllib.parse.quote(hit['path'])}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                content = answer.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return "gone"
            time.sleep(30 * (attempt + 1))
            continue
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(10 * (attempt + 1))
            continue
        if git_hash(content) != hit["blob"]:
            return "another content"
        target.write_bytes(content)
        return "downloaded"
    return "refused"


def records(data):
    found = [json.loads(file.read_text()) for file in sorted(data.glob("hits-*.json"))]
    return sorted(found, key=lambda record: (list(SEARCHES).index(record["search"]), record["language"]))


def fetch(data, workers):
    files = data / "files"
    files.mkdir(parents=True, exist_ok=True)
    wanted = {hit["blob"]: hit for record in records(data) for hit in record["hits"]}
    print(f"{len(wanted)} distinct contents", flush=True)
    outcome = Counter()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for number, result in enumerate(pool.map(lambda hit: download(hit, files), wanted.values()), start=1):
            outcome[result] += 1
            if number % 1000 == 0:
                print(f"  {number}: {dict(outcome)}", flush=True)
    print(dict(outcome), flush=True)


# ------------------------------------------------------------------------------------------- reading the files

NAMES = {loss.name: (loss.weight, loss.smoothing) for loss in LOSSES}
CALL = re.compile(r"(?<![\w.])(?:\w+\.)*(" + "|".join(NAMES) + r")\s*\(")


def cells_of(content, notebook):
    """The source in a file: its text, or the code cells of a notebook."""
    text = content.decode("utf-8", errors="replace")
    if not notebook:
        return [text]
    try:
        book = json.loads(text)
    except ValueError:
        return []
    cells = book.get("cells") if isinstance(book, dict) else None
    if cells is None and isinstance(book, dict):
        cells = [cell for sheet in book.get("worksheets", []) for cell in sheet.get("cells", [])]
    out = []
    for cell in cells or []:
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            source = cell.get("source", cell.get("input", ""))
            out.append("".join(source) if isinstance(source, list) else str(source))
    return out


def closing(code, start):
    """The position after the parenthesis that closes the one before `start`."""
    depth, end = 1, start
    while end < len(code) and depth:
        depth += code[end] in "([{"
        depth -= code[end] in ")]}"
        end += 1
    return end


def text_match(code):
    """The plain text match: (the loss, the text of the call) for each `Name(...)` with a weight and a smoothing."""
    code = "\n".join(
        line.split("#", 1)[0] if "'" not in line and '"' not in line else line for line in code.split("\n")
    )
    for match in CALL.finditer(code):
        if re.search(r"(class|def)\s+$", code[max(0, match.start() - 12) : match.start()]):
            continue
        end = closing(code, match.end())
        inside = code[match.end() : end - 1]
        weights, smoothing = NAMES[match.group(1)]
        named = [re.search(rf"(?<![\w.]){name}\s*=(?!=)", inside) for name in (*weights, smoothing)]
        if any(named[:-1]) and named[-1]:
            yield match.group(1), " ".join(code[match.start() : end].split())


def read_blob(content, path, notebook):
    """What the scan and the text match find in one file."""
    code = "\n".join(cells_of(content, notebook))
    out = {"state": "read", "calls": [], "text": sorted(set(text_match(code)))}
    try:
        found = scan_source(content, path, notebook=notebook, every=True)
    except (SyntaxError, RecursionError, ValueError, MemoryError):
        return dict(out, state="unparsed")
    for finding in found:
        out["calls"].append(
            {
                "library": finding.library,
                "function": finding.function.split(" ")[0].rsplit(".", 1)[-1],
                "cell": finding.cell,
                "line": finding.line,
                "weight": finding.weight_state,
                "smoothing": finding.smoothing_state,
                "default": finding.smoothing_default,
                "written": [finding.weight, finding.smoothing],
                "remark": finding.remark,
            }
        )
    return out


def read_files(data):
    """One row for each candidate: the hit, with the calls that the scan finds and the losses of the text match."""
    files = data / "files"
    read = {}
    rows = []
    for record in records(data):
        notebook = record["language"] == "notebooks"
        for hit in record["hits"]:
            key = (hit["blob"], notebook)
            if key not in read and (files / hit["blob"]).exists():
                read[key] = read_blob((files / hit["blob"]).read_bytes(), hit["path"], notebook)
            row = {"search": record["search"], "language": record["language"], **hit}
            row.update(read.get(key) or {"state": "missing", "calls": [], "text": []})
            rows.append(row)
    return rows


def both(call):
    return "off" not in (call["weight"], call["smoothing"])


def kind(call):
    """What a call that passes both fixes: one of KINDS."""
    if call["weight"] == call["smoothing"] == "set":
        return KINDS[0]
    if call["weight"] == "set" and call["default"] is not None:
        return KINDS[1] if call["default"] > 0 else KINDS[2]
    return KINDS[3]


def tally(rows, test):
    """Files, distinct contents, repositories and repositories that are not forks with a call that passes `test`."""
    chosen = [row for row in rows if any(test(call) for call in row["calls"])]
    return {
        "files": len(chosen),
        "contents": len({row["blob"] for row in chosen}),
        "repositories": len({row["repository"] for row in chosen}),
        "not forks": len({row["repository"] for row in chosen if not row["fork"]}),
    }


def by_kind(rows):
    """The files and the repositories that pass both, each under the first of KINDS that one of its calls has."""
    first = {}
    for row in rows:
        kinds = [KINDS.index(kind(call)) for call in row["calls"] if both(call)]
        if kinds:
            first[(row["repository"], row["path"])] = min(kinds)
    repositories = {}
    for (repository, _), number in first.items():
        repositories[repository] = min(number, repositories.get(repository, number))
    return {
        name: {"files": list(first.values()).count(number), "repositories": list(repositories.values()).count(number)}
        for number, name in enumerate(KINDS)
    }


def summary(rows):
    out = {"files": len(rows), "read": sum(row["state"] == "read" for row in rows)}
    out["could not be downloaded"] = sum(row["state"] == "missing" for row in rows)
    out["could not be parsed"] = sum(row["state"] == "unparsed" for row in rows)
    out["has a call"] = tally(rows, lambda call: True)
    out["passes both"] = tally(rows, both)
    out["sets both"] = tally(rows, lambda call: both(call) and kind(call) == KINDS[0])
    out["what the calls fix"] = by_kind(rows)
    return out


def counted_calls(row):
    """The row with the calls of the libraries that its search was made for."""
    return dict(row, calls=[call for call in row["calls"] if call["library"] in SEARCHES[row["search"]][0]])


def once(rows):
    """A file that several searches return is one file, with the calls that are counted in any of them."""
    files = {}
    for row in rows:
        file = files.setdefault((row["repository"], row["path"]), dict(row, calls=[]))
        file["calls"] += [call for call in row["calls"] if call not in file["calls"]]
    return list(files.values())


def draw(items):
    items = sorted(items)
    random.Random(SEED).shuffle(items)
    return items[:SAMPLE]


def samples(rows):
    """What is read one by one: name -> (how many there are, the keys of those that are drawn)."""
    calls, pairs = {}, set()
    for row in rows:  # each content once
        names = {loss.name for loss in LOSSES if loss.library in SEARCHES[row["search"]][0]}
        for call in row["calls"]:
            if both(call):
                calls[f"{row['blob'][:12]}:{call['cell'] or 0}:{call['line']}"] = kind(call) == KINDS[0]
        scanned = {call["function"] for call in row["calls"] if both(call)}
        pairs |= {f"{row['blob'][:12]}:{name}" for name, _ in row["text"] if name in names and name not in scanned}
    out = {
        "the scan: sets both": [key for key, sets in calls.items() if sets],
        "the scan: passes both, with something left open": [key for key, sets in calls.items() if not sets],
        "the text match has a call and the scan has not": list(pairs),
    }
    return {name: (len(keys), draw(keys)) for name, keys in out.items()}


def statement(source, line, name):
    """The text from the start of a line up to the parenthesis that closes the call of `name`."""
    start = end = sum(len(text) + 1 for text in source.split("\n")[: line - 1])
    while name not in source[start:end] and end - start < 3000:
        opening = source.find("(", end)
        if opening < 0:
            break
        end = closing(source, opening + 1)
    return " ".join(source[start:end].split())


COMMON = {"torch", "tensor", "Tensor", "to", "device", "cuda", "float", "self", "args", "np", "array", "from_numpy"}
LIBRARIES = "torch|keras|tensorflow|timm|monai|segmentation|toolbelt|mmpretrain|mmcls|paddle|mindspore|loss"


def listing(data, rows, drawn):
    """The drawn calls with what is needed to judge them, for the reading."""
    files = {}
    for row in rows:  # a content that several searches return, with the calls that are counted in any of them
        file = files.setdefault(row["blob"][:12], dict(row, calls=[]))
        file["calls"] += [call for call in row["calls"] if call not in file["calls"]]
    out = []
    for name, (total, keys) in drawn.items():
        out.append(f"\n===== {name}: {len(keys)} of {total}\n")
        for key in keys:
            row = files[key.split(":")[0]]
            cells = cells_of((data / "files" / row["blob"]).read_bytes(), row["language"] == "notebooks")
            shown = [f"--- {key}   ({row['search']}, {row['language']}, {row['path'].rsplit('/', 1)[-1]})"]
            if key.count(":") == 2:
                call = next(c for c in row["calls"] if f"{c['cell'] or 0}:{c['line']}" == key.split(":", 1)[1])
                source = cells[(call["cell"] or 1) - 1]
                shown.append("    " + statement(source, call["line"], call["function"])[:700])
                shown.append(
                    f"    scan: weight {call['weight']} [{call['written'][0]}], smoothing {call['smoothing']} "
                    f"[{call['written'][1]}], default {call['default']}; {call['remark']}"
                )
                words = {word for text in call["written"] for word in re.findall(r"[A-Za-z_]\w*", text)[1:]}
                wanted = (words - COMMON) | {call["function"]}
            else:
                wanted = {key.split(":")[1]}
                shown += ["    " + text[:700] for found, text in row["text"] if found in wanted][:3]
                shown += [
                    f"    scan: {c['function']} at {c['cell'] or 0}:{c['line']}, weight {c['weight']}, "
                    f"smoothing {c['smoothing']}; {c['remark']}"
                    for c in row["calls"]
                ]
            lines = [line.strip() for cell in cells for line in cell.split("\n")]
            imports = [line for line in lines if re.match(r"(import|from)\s", line) and re.search(LIBRARIES, line)]
            shown += ["    | " + line[:160] for line in dict.fromkeys(imports)][:5]
            for word in sorted(wanted):
                pattern = rf"(\b{word}\b\s*=(?!=))|(def .*\b{word}\b)|(class\s+{word}\b)|(['\"]-*{word}['\"])"
                defined = [line for line in lines if re.search(pattern, line)]
                shown += [f"    > {line[:200]}" for line in dict.fromkeys(defined)][:3]
            out.append("\n".join(shown))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------- the page


def cell(count, forks):
    if not count["files"]:
        return "0"
    apart = f", {count['not forks']}" if forks else ""
    return f"{count['files']} ({count['contents']}; {count['repositories']}{apart})"


def paragraph(*sentences):
    return textwrap.fill(" ".join(sentences), width=118)


def bullets(texts):
    return "\n".join(textwrap.fill(text, 118, initial_indent="- ", subsequent_indent="  ") for text in texts)


def page(results):
    every = results["together"]["every search"]
    forks = bool(results["in forks"])
    proportion = []
    for language, noun in (("Python", "Python files"), ("notebooks", "notebooks")):
        counted = sorted({count for count, _ in results["phrase alone"][language]})
        found = results["searches"][f"pytorch, {language}"]
        number = f"{counted[0]}" if len(counted) == 1 else f"between {counted[0]} and {counted[-1]}"
        proportion.append(
            f"For the phrase `{COUNTED.strip(chr(34))}` alone the code search reported {number} {noun} in "
            f"{len(results['phrase alone'][language])} requests; the search with `label_smoothing` returned "
            f"{found['files']}, and in {found['passes both']['files']} of them a call passes both and in "
            f"{found['sets both']['files']} a call sets both."
        )
    parts = [
        "# How often do public projects pass a class weight and label smoothing to the same loss?",
        paragraph(
            "Written by `survey/survey.py report`; no count on this page is typed by hand. The rules are at the top",
            "of the script and were committed before the survey was run.",
            f"The searches were made on {results['dates']}, and the files were read by `src/lossaudit/scan.py` with",
            f"the git hash `{results['scan'][:12]}`.",
        ),
        "## Counts",
        paragraph(
            "Each cell reads: files (distinct contents; repositories" + (", of which not forks)." if forks else ")."),
            "A file *passes both* when a call has a weight and a smoothing of which neither is switched off,",
            "and *sets both* when the smoothing is a number above zero and the weight is a value where the call is",
            "written.",
        ),
    ]
    table = [
        "| Library | Search | Language | Files returned | Read | Has a call of the loss | Passes both | Sets both |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, row in results["searches"].items():
        search, language = name.split(", ")
        table.append(
            f"| {', '.join(SEARCHES[search][0])} | `{SEARCHES[search][1]}` | {language} | {row['files']} | "
            f"{row['read']} | {cell(row['has a call'], forks)} | {cell(row['passes both'], forks)} | "
            f"{cell(row['sets both'], forks)} |"
        )
    for name, row in results["together"].items():
        table.append(
            f"| **{name[0].upper() + name[1:]}** | | both | {row['files']} | {row['read']} | "
            f"{cell(row['has a call'], forks)} | {cell(row['passes both'], forks)} | "
            f"{cell(row['sets both'], forks)} |"
        )
    parts += [
        "\n".join(table),
        paragraph(
            f"Of the {every['files']} files, {every['could not be downloaded']} could not be downloaded at the indexed",
            f"commit and {every['could not be parsed']} could not be parsed.",
            "A file that several searches return is counted once in the last row.",
            "None of the files is in a fork: the code search returned none."
            if not results["in forks"]
            else f"{results['in forks']} of the files are in forks.",
        ),
        "## What the calls fix",
        paragraph(
            "The files and repositories of the last row that pass both, each under the first line that one of its",
            "calls fits. A call with a smoothing of zero by default has both in use only when a run changes the",
            "default.",
        ),
    ]
    table = ["| | Files | Repositories |", "|---|---|---|"]
    for name, count in every["what the calls fix"].items():
        table.append(f"| {name[0].upper() + name[1:]} | {count['files']} | {count['repositories']} |")
    parts += [
        "\n".join(table),
        "## In proportion",
        paragraph(*proportion, "The number for the phrase alone is GitHub's own estimate."),
        "## Checks on the scan",
    ]
    table = ["| Read one by one | In all | Read | As the scan says | Not as the scan says |", "|---|---|---|---|---|"]
    for name, check in results["checks"].items():
        table.append(
            f"| {name[0].upper() + name[1:]} | {check['in all']} | {check['read']} | {check['agree']} | "
            f"{check['disagree']} |"
        )
    parts += [
        "\n".join(table),
        paragraph(
            "The calls are drawn at random with a fixed seed, each distinct content once, and each was read in its",
            "file. For the first two rows the question was whether the call is a call of the library's loss and",
            "belongs in the row where the scan puts it: both set where the call is written, or both passed with",
            "something left open. The lines of the table *What the calls fix* below its first were not checked one",
            "by one. For the third row the question was whether the scan was right to leave the call out: because",
            "one of the two is switched off, or because the text is not a call of the library's loss (a function of",
            "the same name in another library, a class of the project's own, a comment, a docstring).",
        ),
    ]
    found = [(name, what, count) for name, check in results["checks"].items() for what, count in check["found"].items()]
    if found:
        table = ["| Not as the scan says | Calls | What the file shows |", "|---|---|---|"]
        table += [
            f"| {name[0].upper() + name[1:]} | {count} | {what[0].upper() + what[1:]} |" for name, what, count in found
        ]
        parts.append("\n".join(table))
    if results["notes"]:
        parts.append(bullets(results["notes"]))
    ranges = [
        sum(search[name] for search in results["ranges"].values()) for name in next(iter(results["ranges"].values()))
    ]
    limits = [
        "The counts are lower bounds for the searched phrases, not estimates for all public code. The PyTorch search "
        "needs `weight` as the first written argument of `CrossEntropyLoss`, so a call that names `label_smoothing` "
        "first, or the function `cross_entropy` in a file without that phrase, was not searched for.",
        "The code search covers default branches and files below 384 KB, its index is not complete, and its answers "
        f"change from one request to the next. Of the {ranges[0]} ranges of file sizes that were read, {ranges[1]} "
        f"were asked more than once because the answer was incomplete, and {ranges[2]} held more files of one size "
        "than the search returns.",
        "A call that passes both does not tell how large the weights are. How far the decision moves grows with the "
        "ratio of the weights; the README of the package gives the sizes.",
        "The scan does not find a loss that a project writes itself, a copy of a library's loss, targets that are "
        "smoothed by hand, or options that are set in a configuration file.",
        "Public repositories hold many exercises, course projects and copies. A file here is not a deployed model.",
    ]
    parts += ["## Limits", bullets(limits)]
    return "\n\n".join(parts) + "\n"


def report(data):
    rows = read_files(data)
    (data / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    counted = [counted_calls(row) for row in rows]
    results = {"scan": git_hash(Path(scan_source.__code__.co_filename).read_bytes()), "searches": {}, "together": {}}
    results["dates"] = " and ".join(sorted({record["date"] for record in records(data)}))
    for name in SEARCHES:
        for language in LANGUAGES:
            chosen = [row for row in counted if (row["search"], row["language"]) == (name, language)]
            results["searches"][f"{name}, {language}"] = summary(chosen)
    results["together"]["PyTorch"] = summary(once([row for row in counted if row["search"] == "pytorch"]))
    results["together"]["every search"] = summary(once(counted))
    results["in forks"] = sum(row["fork"] for row in once(counted))
    results["phrase alone"] = json.loads((data / "counted.json").read_text())
    results["ranges"] = {
        f"{record['search']}, {record['language']}": {
            "ranges of sizes": len(record["ranges"]),
            "asked more than once": sum(r["asked"] > 1 for r in record["ranges"]),
            "cut off at 1000 results": sum(r["cut off"] for r in record["ranges"]),
        }
        for record in records(data)
    }

    contents = list({(row["blob"], row["search"]): row for row in counted if row["state"] != "missing"}.values())
    drawn = samples(contents)
    (data / "to_read.txt").write_text(listing(data, contents, drawn))
    file = HERE / "validation.json"
    validation = json.loads(file.read_text()) if file.exists() else {"verdicts": {}, "notes": []}
    results["checks"] = {}
    for name, (total, keys) in drawn.items():
        given = [validation["verdicts"].get(key) for key in keys]
        results["checks"][name] = {
            "in all": total,
            "read": sum(verdict is not None for verdict in given),
            "agree": sum(verdict == RIGHT for verdict in given),
            "disagree": sum(verdict not in (None, RIGHT) for verdict in given),
            "found": dict(Counter(verdict for verdict in given if verdict not in (None, RIGHT)).most_common()),
        }
    results["notes"] = validation["notes"]

    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "README.md").write_text(page(results))
    print(page(results))


def rewrite():
    """The page again from the saved results, with the notes of validation.json as they now are.  Needs no data."""
    results = json.loads((HERE / "results.json").read_text())
    results["notes"] = json.loads((HERE / "validation.json").read_text())["notes"]
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "README.md").write_text(page(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["search", "fetch", "report", "page"])
    parser.add_argument("--data", type=Path, default=HERE / "data", help="where the lists and the files are kept")
    parser.add_argument("--only", nargs="*", help="only these searches (for a trial)")
    parser.add_argument("--sizes", type=int, nargs=2, default=[0, LARGEST], help="only these file sizes (for a trial)")
    parser.add_argument("--workers", type=int, default=8, help="downloads at a time")
    args = parser.parse_args()
    if args.step == "search":
        search(args.data, args.only, *args.sizes)
    elif args.step == "fetch":
        fetch(args.data, args.workers)
    elif args.step == "report":
        report(args.data)
    else:
        rewrite()


if __name__ == "__main__":
    sys.exit(main())

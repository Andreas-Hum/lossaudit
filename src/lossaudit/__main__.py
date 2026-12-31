"""The `lossaudit` command, also run by `python -m lossaudit`.

    lossaudit                                   a short tour, computed on the spot
    lossaudit check LOSS --classes K            what `lossaudit.check` reports for a loss
    lossaudit check-binary LOSS                 what `lossaudit.check_binary` reports for a one-logit loss
    lossaudit scan PATH ...                     the calls in source files that pass a class weight and label
                                                smoothing to the same loss (`lossaudit.scan`)

LOSS is `package.module:name`, or a Python expression in which `torch`, `nn`, `F` and `lossaudit` are imported.
A check ends with status 0 when the loss keeps the decision, with status 1 when it does not, and with status 2
when the loss could not be checked.  A scan ends with status 0 when it finds no such call, with status 1 when it
finds one, and with status 2 when there was nothing it could read.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from . import __version__, check, check_binary, fixes, flip_ratio
from .scan import scan_paths

_EXAMPLES = """examples:
  lossaudit check "nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)" --classes 3 --weights 1 1 30
  lossaudit check myproject.losses:criterion --classes 10
  lossaudit check-binary "nn.BCEWithLogitsLoss(pos_weight=pos_weight)" --pos-weight 20
  lossaudit scan train.py src/

LOSS is package.module:name (the current directory is searched first), or a Python expression.  In an expression
torch, nn (torch.nn), F (torch.nn.functional) and lossaudit are imported, w holds the --weights and pos_weight the
--pos-weight, both in double precision.  The status is 0 when the loss keeps the decision, 1 when it does not,
and 2 when the loss could not be checked.

scan reads Python files and notebooks without running them and lists the calls that pass a class weight and label
smoothing to the same loss.  Its status is 0 when there is none, 1 when there is one, and 2 when nothing could be
read.  A call that is meant as it stands is left out when one of its lines carries the comment  # lossaudit: ignore
"""

_FINDING = "https://github.com/Andreas-Hum/lossaudit#the-finding"


def tour() -> None:
    ce, bce = F.cross_entropy, F.binary_cross_entropy_with_logits
    w = torch.tensor([1.0, 1.0, 30.0], dtype=torch.float64)
    print(f"lossaudit {__version__}, torch {torch.__version__}\n")
    print("Three classes. The last one is rare and carries weight 30: w = [1, 1, 30], smoothing 0.1.")
    cases = [
        ("cross_entropy", None, lambda z, y: ce(z, y, reduction="none")),
        ("cross_entropy(label_smoothing=0.1)", None, lambda z, y: ce(z, y, label_smoothing=0.1, reduction="none")),
        ("cross_entropy(weight=w)", w, lambda z, y: ce(z, y, weight=w, reduction="none")),
        (
            "cross_entropy(weight=w, label_smoothing=0.1)",
            w,
            lambda z, y: ce(z, y, weight=w, label_smoothing=0.1, reduction="none"),
        ),
        (
            "lossaudit.fixes.cross_entropy(weight=w, label_smoothing=0.1)",
            w,
            lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=0.1, reduction="none"),
        ),
    ]
    for name, weights, loss in cases:
        print(f"  {name:<61} {check(loss, 3, class_weights=weights).summary}")
    ratio = flip_ratio(lambda v: lambda z, y: ce(z, y, weight=v, label_smoothing=0.1, reduction="none"), 3)
    print(
        f"\n  cross_entropy(weight, label_smoothing=0.1) starts deciding certain inputs wrongly at weight ratio "
        f"{ratio:.1f}"
    )

    r = torch.tensor(20.0, dtype=torch.float64)
    print("\nOne logit (binary or multi-label). The label is rare and carries pos_weight = 20, smoothing 0.1.")
    binary_cases = [
        ("binary_cross_entropy_with_logits(pos_weight=20)", lambda z, y: bce(z, y, pos_weight=r, reduction="none")),
        ("... with targets smoothed towards 1/2", lambda z, y: bce(z, 0.9 * y + 0.05, pos_weight=r, reduction="none")),
        (
            "lossaudit.fixes.binary_cross_entropy_with_logits(...)",
            lambda z, y: fixes.binary_cross_entropy_with_logits(
                z, y, pos_weight=r, label_smoothing=0.1, reduction="none"
            ),
        ),
    ]
    for name, loss in binary_cases:
        print(f"  {name:<61} {check_binary(loss, pos_weight=20).summary}")


def _loss(spec: str, modules: Sequence[str], names: dict[str, Any]) -> Any:
    """The loss that `spec` names: `package.module:name`, or a Python expression."""
    if "" not in sys.path:
        sys.path.insert(0, "")  # the current directory, as `python -m` has it
    module, colon, name = spec.partition(":")
    if colon and re.fullmatch(r"[\w.]+", module) and re.fullmatch(r"[\w.]+", name):
        found: Any = importlib.import_module(module)
        for part in name.split("."):
            found = getattr(found, part)
        return found
    names = {"torch": torch, "nn": torch.nn, "F": F, "lossaudit": sys.modules[__package__], **names}
    for extra in modules:
        importlib.import_module(extra)
        names[extra.partition(".")[0]] = sys.modules[extra.partition(".")[0]]
    return eval(spec, names)


def scan(paths: Sequence[str]) -> int:
    """List the calls in files and directories that pass a class weight and label smoothing to the same loss."""
    try:
        result = scan_paths(paths)
    except FileNotFoundError as err:
        print(f"lossaudit: {err}", file=sys.stderr)
        return 2
    if result.unreadable:
        names = ", ".join(result.unreadable[:5]) + (", ..." if len(result.unreadable) > 5 else "")
        print(f"lossaudit: {_count(len(result.unreadable), 'file')} could not be parsed: {names}", file=sys.stderr)
    if not result.files:
        print("lossaudit: no Python file or notebook could be read", file=sys.stderr)
        return 2
    for finding in result.findings:
        print(finding)
    read = _count(len(result.files), "file")
    if not result.findings:
        print(f"No call passes a class weight and label smoothing to the same loss ({read} read).")
        return 0
    calls = len(result.findings)
    files = len({finding.path for finding in result.findings})
    both = sum(finding.sets_both for finding in result.findings)
    verb = "passes" if calls == 1 else "pass"
    print(f"\n{_count(calls, 'call')} in {files} of {read} {verb} a class weight and label smoothing to the same loss.")
    if both == calls:
        print("Both are set where the call is written." if calls == 1 else "In all of them both are set as written.")
    else:
        print(f"Both are set where the call is written in {both} of {calls}; the rest depends on values left open.")
    print(
        "\nWith both in use the weight also multiplies the smoothing mass, and the loss stops asking for the weighted\n"
        f"decision ({_FINDING}).  By how much depends on the weights:\n"
        "`lossaudit check` measures it, and lossaudit.fixes has drop-in replacements for the PyTorch calls.\n"
        "A call that is meant as it stands is left out when one of its lines carries the comment  # lossaudit: ignore"
    )
    return 1


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lossaudit",
        description="What does a loss function ask for?  Without a command: a short tour, computed on the spot.",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"lossaudit {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="{check,check-binary,scan}")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("loss", metavar="LOSS", help="package.module:name, or a Python expression")
    shared.add_argument(
        "--import",
        dest="modules",
        action="append",
        default=[],
        metavar="MODULE",
        help="a module to import before LOSS is evaluated (may be given more than once)",
    )
    several = commands.add_parser("check", parents=[shared], help="check a loss for several classes")
    several.add_argument("--classes", type=int, required=True, metavar="K", help="the number of classes")
    several.add_argument(
        "--weights",
        type=float,
        nargs="+",
        metavar="W",
        help="the class weights the decision is meant to carry, one per class (w in the expression)",
    )
    several.add_argument("--one-hot", action="store_true", help="the loss takes one-hot targets, not class indices")
    several.add_argument("--samples", type=int, metavar="N", help="the number of random label distributions")
    several.add_argument("--seed", type=int, default=0, help="the seed of the random label distributions")
    binary = commands.add_parser("check-binary", parents=[shared], help="check a one-logit loss")
    binary.add_argument(
        "--pos-weight",
        type=float,
        metavar="R",
        help="the weight on positives the decision is meant to carry (pos_weight in the expression)",
    )
    binary.add_argument("--intended", type=float, metavar="T", help="the intended threshold itself")
    scanned = commands.add_parser(
        "scan", help="find the calls in source files that pass a class weight and label smoothing together"
    )
    scanned.add_argument("paths", nargs="+", metavar="PATH", help="a Python file, a notebook or a directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        tour()
        return 0
    if args.command == "scan":
        return scan(args.paths)
    several = args.command == "check"
    if several and args.weights is not None and len(args.weights) != args.classes:
        parser.error("--weights takes one weight per class")
    given = args.weights if several else args.pos_weight
    value = None if given is None else torch.tensor(given, dtype=torch.float64)
    try:
        loss = _loss(args.loss, args.modules, {"w" if several else "pos_weight": value})
    except Exception as err:
        print(f"lossaudit: LOSS could not be read ({type(err).__name__}: {err})", file=sys.stderr)
        return 2
    report: Any
    try:
        if several:
            report = check(
                loss,
                args.classes,
                class_weights=value,
                n_samples=args.samples,
                seed=args.seed,
                targets="one_hot" if args.one_hot else "indices",
            )
        else:
            report = check_binary(loss, pos_weight=args.pos_weight, intended=args.intended)
    except (ValueError, TypeError) as err:  # the loss was refused: say why, without a traceback
        said = str(err).replace("pass targets='one_hot'", "pass --one-hot")
        said = said.replace("pass targets='indices'", "leave out --one-hot")
        print(f"lossaudit: {said}", file=sys.stderr)
        return 2
    print(report)
    return 0 if report.keeps_decision else 1


if __name__ == "__main__":
    raise SystemExit(main())

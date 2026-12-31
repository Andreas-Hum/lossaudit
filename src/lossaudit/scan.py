"""Find the calls in source code that pass a class weight and label smoothing to the same loss.

    scan_source(text)        the calls in one piece of Python source
    scan_file(path)          the calls in a Python file, or in the code cells of a notebook
    scan_paths(paths)        the calls in files and directories, with the files that were read

With `every=True`, `scan_source` and `scan_file` return every call of a listed loss, also the calls with one of the
two or with neither, each with the state of its weight and of its smoothing.

In the losses listed in `LOSSES` a class weight multiplies the smoothing mass as well, so the loss no longer asks
for the weighted decision (the finding of the README).  Each of them is a row of `audit/README.md`.

The source is read with the `ast` module.  Nothing is imported and nothing is run, so what the scan knows about a
call is what the file says: the names of the arguments, the numbers that are written out, and the values and
defaults that the same file gives to a name.  It does not follow targets that are smoothed by hand, options that
are set in another file, or a loss that reaches the call through a variable.
"""

from __future__ import annotations

import ast
import json
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

IGNORE = "lossaudit: ignore"  # a call whose lines carry this comment is not reported


@dataclass(frozen=True)
class Loss:
    """A library call in which a weight multiplies labels that carry smoothing mass."""

    library: str
    roots: tuple[str, ...]  # the packages the call is imported from
    name: str
    weight: tuple[str, ...]  # the names of the weight argument
    smoothing: str  # the name of the smoothing argument
    weight_at: int | None = None  # where the weight stands when it is passed without its name
    smoothing_at: int | None = None
    default: float = 0.0  # the smoothing that the library applies when none is passed
    weight_is: str = "a weight"  # "a weight", "per class" (one number is not a class weight) or "a switch"


_KERAS = ("keras", "tensorflow")
_SMP = "segmentation_models_pytorch"

LOSSES: tuple[Loss, ...] = (
    Loss("PyTorch", ("torch",), "CrossEntropyLoss", ("weight",), "label_smoothing", 0, 5),
    Loss("PyTorch", ("torch",), "cross_entropy", ("weight",), "label_smoothing", 2, 7),
    Loss("Keras", _KERAS, "CategoricalFocalCrossentropy", ("alpha",), "label_smoothing", 0, 3, weight_is="per class"),
    Loss("Keras", _KERAS, "categorical_focal_crossentropy", ("alpha",), "label_smoothing", 2, 5, weight_is="per class"),
    Loss(
        "Keras", _KERAS, "BinaryFocalCrossentropy", ("apply_class_balancing",), "label_smoothing", 0, 4, 0.0, "a switch"
    ),
    Loss(
        "Keras",
        _KERAS,
        "binary_focal_crossentropy",
        ("apply_class_balancing",),
        "label_smoothing",
        2,
        6,
        0.0,
        "a switch",
    ),
    Loss("timm", ("timm",), "BinaryCrossEntropy", ("pos_weight",), "smoothing", 5, 0, default=0.1),
    Loss("timm", ("timm",), "create_classification_loss", ("pos_weight",), "smoothing", 5, 2),
    Loss("MONAI", ("monai",), "DiceCELoss", ("weight",), "label_smoothing"),
    Loss(_SMP, (_SMP,), "SoftBCEWithLogitsLoss", ("pos_weight",), "smooth_factor", 4, 3),
    Loss("pytorch_toolbelt", ("pytorch_toolbelt",), "SoftBCEWithLogitsLoss", ("pos_weight",), "smooth_factor", 4, 3),
    Loss("mmpretrain", ("mmpretrain",), "LabelSmoothLoss", ("class_weight", "pos_weight"), "label_smooth_val", None, 0),
)

# A loss that a configuration names by its type, as `dict(type='LabelSmoothLoss', ...)` does in mmpretrain.
CONFIGURED = {loss.name: loss for loss in LOSSES if loss.library == "mmpretrain"}

# What a name stands for by convention when the file does not say (after `from fastai.vision.all import *`, or in
# a notebook whose imports are gone).  Used only for a name that the file itself never binds.
CONVENTIONS = {
    "torch": "torch",
    "nn": "torch.nn",
    "F": "torch.nn.functional",
    "tf": "tensorflow",
    "keras": "keras",
    "timm": "timm",
    "monai": "monai",
    "smp": _SMP,
}
# Libraries whose `nn` and `F` have calls of the same names: with one of them imported, no convention is assumed.
LOOKALIKES = {"mindspore", "paddle", "oneflow", "jittor", "megengine", "tinygrad", "mlx"}

_SKIPPED_DIRECTORIES = {"__pycache__", "node_modules", "site-packages"}
_CELL_MAGICS_OVER_PYTHON = {"time", "timeit", "capture", "prun", "debug"}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@dataclass(frozen=True)
class Finding:
    """One call of a listed loss.  A scan reports the calls that pass a weight and label smoothing together.

    path, line        where the call starts; in a notebook, `cell` is the code cell (counted from 1) and `line` the
                      line within it
    library           the library of the loss, and `function` the loss by its full name
    weight            the weight argument as written, and `smoothing` the smoothing argument ("" when not passed)
    weight_state      "set": a value, as far as the file says; "off": None, or not passed; "open": it depends on
                      something that the file does not fix, such as an option or a parameter
    smoothing_state   "set": a number above zero; "off": zero, or not passed; "open" as for the weight
    smoothing_default for an open smoothing whose default the file gives: that default (0.0 for None)
    remark            what the file says about an open value, for example its default
    source            the first line of the call
    """

    path: str
    line: int
    library: str
    function: str
    weight: str
    smoothing: str
    weight_state: str
    smoothing_state: str
    smoothing_default: float | None = None
    remark: str = ""
    source: str = ""
    cell: int | None = None

    @property
    def passes_both(self) -> bool:
        """Neither the weight nor the smoothing is off: the call can train with both."""
        return "off" not in (self.weight_state, self.smoothing_state)

    @property
    def sets_both(self) -> bool:
        """Both are set where the call is written."""
        return self.weight_state == self.smoothing_state == "set"

    @property
    def where(self) -> str:
        if self.cell is None:
            return f"{self.path}:{self.line}"
        return f"{self.path}: cell {self.cell}, line {self.line}"

    @property
    def summary(self) -> str:
        names = " and ".join(text.partition("=")[0] for text in (self.weight, self.smoothing) if text)
        if not self.passes_both:
            return f"{self.function} with {names or 'neither a weight nor smoothing'}"
        return f"{self.function} {'sets' if self.sets_both else 'is passed'} {names} together"

    def __str__(self) -> str:
        note = f"\n    note: {self.remark}" if self.remark else ""
        return f"{self.where}: {self.summary}\n    {self.source}{note}"


@dataclass
class Scan:
    """What `scan_paths` read: the findings, the files that were read and the files that could not be parsed."""

    findings: list[Finding] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------- what a file says


@dataclass(frozen=True)
class _Given:
    """One thing a file gives to a name: a value that is written out, or the name it is read from."""

    kind: str  # "number", "none", "truth", "sequence", "name" or "other" (something the scan cannot read)
    value: object = None
    node: ast.expr | None = None  # for "name": the expression the value is read from
    fixed: bool = False  # a plain assignment, where a parameter or an option only has a default


def _number(node: ast.AST) -> float | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _number(node.operand)
        return None if inner is None else -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _identifier(node: ast.AST) -> str | None:
    """The name a value is read from: `x`, `args.x` or `config['x']`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def _given(node: ast.expr | None, fixed: bool = False) -> _Given:
    if node is None:
        return _Given("other")
    number = _number(node)
    if number is not None:
        return _Given("number", number, fixed=fixed)
    if isinstance(node, ast.Constant) and node.value is None:
        return _Given("none", fixed=fixed)
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return _Given("truth", node.value, fixed=fixed)
    if isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.ListComp)):
        return _Given("sequence", fixed=fixed)
    if _identifier(node) is not None:
        return _Given("name", node=node)
    return _Given("other")


def _branches(node: ast.expr) -> list[ast.expr]:
    """What an expression can be: `a if x else b` and `a or b` can be a or b, and `float(a)` is a."""
    if isinstance(node, ast.IfExp):
        return _branches(node.body) + _branches(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [branch for value in node.values for branch in _branches(value)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
        if len(node.args) == 1 and not node.keywords:
            return _branches(node.args[0])
    return [node]


def _written(node: ast.expr) -> _Given:
    """What one written expression gives: its value, or for `x.get('name', 0.1)` and `getattr(x, 'name', 0.1)`
    the default, which is not fixed."""
    if isinstance(node, ast.Call):
        func = node.func
        get = isinstance(func, ast.Attribute) and func.attr == "get" and 1 <= len(node.args) <= 2
        attr = isinstance(func, ast.Name) and func.id == "getattr" and 2 <= len(node.args) <= 3
        if get or attr:
            default = _given(node.args[-1]) if len(node.args) == (2 if get else 3) else _Given("none")
            if default.kind in ("number", "none", "truth", "sequence"):
                return default
    return _given(node, fixed=True)


def _holds_options(func: ast.expr) -> bool:
    """Whether a call builds an object whose entries are options: `dict(...)`, or a namespace from `types` or
    `argparse`."""
    if isinstance(func, ast.Name):
        return func.id in ("dict", "SimpleNamespace", "Namespace")
    return isinstance(func, ast.Attribute) and func.attr in ("SimpleNamespace", "Namespace")


def _option(call: ast.Call) -> tuple[str, _Given] | None:
    """The name and the default of an option that `add_argument` defines."""
    flags = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    keywords = {k.arg: k.value for k in call.keywords if k.arg}
    dest = keywords.get("dest")
    if isinstance(dest, ast.Constant) and isinstance(dest.value, str):
        name = dest.value
    else:
        long = [f for f in flags if f.startswith("--")] or flags
        if not long:
            return None
        name = long[0].lstrip("-").replace("-", "_")
    if "default" in keywords:
        return name, _given(keywords["default"])
    action = keywords.get("action")
    if isinstance(action, ast.Constant) and action.value in ("store_true", "store_false"):
        return name, _Given("truth", action.value == "store_false")
    return name, _Given("none")


@dataclass
class _Unit:
    """One piece of source that is parsed on its own: a file, or a code cell of a notebook."""

    tree: ast.AST
    lines: list[str]
    cell: int | None = None


class _File:
    """What the units of one file say about their names."""

    def __init__(self, units: Sequence[_Unit]) -> None:
        self.parent: dict[int, ast.AST] = {}
        self.imports: dict[str, str] = {}  # a name -> the dotted path it was imported as
        self.bound: set[str] = set()  # every name the file binds in another way
        self.modules: set[str] = set()  # the top-level packages that are imported
        self.parameters: dict[int, dict[str, _Given]] = {}  # a function -> its parameters and their defaults
        self.local: dict[int, dict[str, list[_Given]]] = {}  # a function -> the names assigned inside it
        self.top: dict[str, list[_Given]] = {}  # the names assigned outside every function and class
        self.fields: dict[int, dict[str, list[_Given]]] = {}  # a class -> the names assigned in its body
        self.own: dict[int, dict[str, list[_Given]]] = {}  # a class -> what its methods assign to `self.name`
        self.loose: dict[str, list[_Given]] = {}  # options, entries of dictionaries, attributes of other objects
        for unit in units:
            for node in ast.walk(unit.tree):
                for child in ast.iter_child_nodes(node):
                    self.parent[id(child)] = node
        for unit in units:
            self._collect(unit.tree)

    def scopes(self, node: ast.AST) -> tuple[list[ast.AST], ast.ClassDef | None, ast.AST | None]:
        """The functions around a node (the innermost first), the class around it, and the nearest of them."""
        functions: list[ast.AST] = []
        enclosing: ast.ClassDef | None = None
        nearest: ast.AST | None = None
        current = self.parent.get(id(node))
        while current is not None:
            if isinstance(current, _FUNCTIONS):
                functions.append(current)
            elif isinstance(current, ast.ClassDef) and enclosing is None:
                enclosing = current
            if nearest is None and isinstance(current, (*_FUNCTIONS, ast.ClassDef)):
                nearest = current
            current = self.parent.get(id(current))
        return functions, enclosing, nearest

    def _record(self, target: ast.expr, given: _Given) -> None:
        functions, enclosing, nearest = self.scopes(target)
        if isinstance(target, ast.Name):
            if isinstance(nearest, ast.ClassDef):
                self.fields.setdefault(id(nearest), {}).setdefault(target.id, []).append(given)
                self.loose.setdefault(target.id, []).append(given)
            elif functions:
                self.local.setdefault(id(functions[0]), {}).setdefault(target.id, []).append(given)
            else:
                self.top.setdefault(target.id, []).append(given)
            return
        name = _identifier(target)
        if name is None:
            return
        of_self = isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self"
        if of_self and enclosing is not None:
            self.own.setdefault(id(enclosing), {}).setdefault(name, []).append(given)
        else:
            self.loose.setdefault(name, []).append(given)

    def _buffer(self, call: ast.Call) -> None:
        """`self.register_buffer("weight", w)` in a module makes `self.weight`."""
        arguments = dict(zip(("name", "tensor"), call.args, strict=False))
        arguments.update({keyword.arg: keyword.value for keyword in call.keywords if keyword.arg})
        name, value = arguments.get("name"), arguments.get("tensor")
        owner = call.func.value if isinstance(call.func, ast.Attribute) else None
        enclosing = self.scopes(call)[1]
        if not (isinstance(owner, ast.Name) and owner.id == "self") or enclosing is None or value is None:
            return
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            for branch in _branches(value):
                self.own.setdefault(id(enclosing), {}).setdefault(name.value, []).append(_written(branch))

    def _collect(self, tree: ast.AST) -> None:
        recorded: set[int] = set()  # the targets whose value was recorded
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.partition(".")[0]
                    self.modules.add(top)
                    self.imports.setdefault(alias.asname or top, alias.name if alias.asname else top)
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module:  # a relative import is the project's own code
                    self.bound.update(alias.asname or alias.name for alias in node.names)
                    continue
                self.modules.add(node.module.partition(".")[0])
                for alias in node.names:
                    if alias.name != "*":
                        self.imports.setdefault(alias.asname or alias.name, f"{node.module}.{alias.name}")
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
                if not isinstance(node, ast.Lambda):
                    self.bound.add(node.name)
                if not isinstance(node, ast.ClassDef):
                    arguments = node.args
                    positional = arguments.posonlyargs + arguments.args
                    defaults: list[ast.expr | None] = [None] * (len(positional) - len(arguments.defaults))
                    defaults += arguments.defaults
                    every = positional + arguments.kwonlyargs
                    self.parameters[id(node)] = {
                        arg.arg: _given(default)
                        for arg, default in zip(every, defaults + arguments.kw_defaults, strict=True)
                    }
            elif isinstance(node, ast.arg):
                self.bound.add(node.arg)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if node.value is not None:
                    pairs = [(target, node.value) for target in targets]
                    for target in targets:  # a, b = 1, 2 assigns each name its own value
                        if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                            if len(target.elts) == len(node.value.elts):
                                pairs.extend(zip(target.elts, node.value.elts, strict=True))
                    for target, value in pairs:
                        if _identifier(target) is not None:
                            recorded.add(id(target))
                            for branch in _branches(value):  # w = v if x else None gives the name v and None
                                self._record(target, _written(branch))
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    option = _option(node)
                    if option is not None:
                        self.loose.setdefault(option[0], []).append(option[1])
                elif _holds_options(node.func):  # dict(smoothing=0.1), SimpleNamespace(smoothing=0.1)
                    for keyword in node.keywords:
                        if keyword.arg:
                            self.loose.setdefault(keyword.arg, []).append(_given(keyword.value))
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "register_buffer":
                    self._buffer(node)
            elif isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        self.loose.setdefault(key.value, []).append(_given(value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.bound.add(node.id)
                if id(node) not in recorded:  # bound by a loop, a `with`, an unpacking: a value the scan cannot read
                    self._record(node, _Given("other"))

    def look(self, node: ast.expr, seen: frozenset[int] = frozenset()) -> list[_Given]:
        """Everything the file gives to the name that `node` reads, looked up from where `node` stands."""
        found: list[_Given] = []
        functions, enclosing, _ = self.scopes(node)
        if isinstance(node, ast.Name):
            for function in functions:
                default = self.parameters.get(id(function), {}).get(node.id)
                found = ([default] if default is not None else []) + self.local.get(id(function), {}).get(node.id, [])
                if found:
                    break
            else:
                found = self.top.get(node.id, [])
        else:
            name = _identifier(node)
            if name is None:
                return []
            base = node.value if isinstance(node, ast.Attribute) else None
            if isinstance(base, ast.Name) and base.id == "self" and enclosing is not None:
                found = self.own.get(id(enclosing), {}).get(name, []) + self.fields.get(id(enclosing), {}).get(name, [])
            else:
                found = self.loose.get(name, [])
        out: list[_Given] = []
        for given in found:
            if given.kind != "name":
                out.append(given)
            elif given.node is not None and id(given.node) not in seen:
                behind = self.look(given.node, seen | {id(given.node)})
                out.extend(replace(g, fixed=False) for g in behind) if behind else out.append(_Given("other"))
        return out

    def read(self, node: ast.expr) -> tuple[str, object, bool]:
        """What an argument is, as far as the file says: its kind, its value, and whether that is certain.

        The kind is "number", "none", "truth" or "sequence" when the file gives one such value, "mixed" when None
        is one of several things the argument can be, and "other" for everything else.  It is certain when the
        value is written in the call or the name is assigned once to it; it is not when the value is only a
        default: of a parameter, of an option, of `kwargs.get('x', 0.1)` or of `getattr(args, 'x', 0.1)`.  A
        conditional, an `or` and `float()` are read through, in the call and in what a name is assigned.
        """
        found: list[_Given] = []
        for branch in _branches(node):
            given = _written(branch)
            if given.kind != "name":
                found.append(given)
                continue
            behind = self.look(branch)
            if not isinstance(branch, ast.Name):  # an attribute or an entry can be given a value elsewhere
                behind = [replace(g, fixed=False) for g in behind]
            found.extend(behind or [_Given("other")])
        kinds = {g.kind for g in found}
        if len(kinds) == 1 and len({g.value for g in found}) == 1 and kinds <= {"number", "none", "truth", "sequence"}:
            return found[0].kind, found[0].value, len(found) == 1 and found[0].fixed
        return ("mixed" if "none" in kinds else "other"), None, True

    def resolve(self, func: ast.AST) -> str | None:
        """The dotted path of what is called, through the imports of the file."""
        parts: list[str] = []
        while isinstance(func, ast.Attribute):
            parts.append(func.attr)
            func = func.value
        if not isinstance(func, ast.Name):
            return None
        base = func.id
        if base in self.imports:
            start = self.imports[base]
        elif base in CONVENTIONS and base not in self.bound and not self.modules & LOOKALIKES:
            start = CONVENTIONS[base]
        else:
            return None
        return ".".join([start, *parts[::-1]])


# ------------------------------------------------------------------------------------------- reading a call


def _loss(path: str) -> Loss | None:
    root, dot, _ = path.partition(".")
    name = path.rpartition(".")[2]
    for loss in LOSSES:
        if dot and name == loss.name and root in loss.roots:
            return loss
    return None


def _argument(call: ast.Call, names: Sequence[str], position: int | None) -> tuple[str, ast.expr] | None:
    """An argument of a call, by one of its names or by its position: (name, value)."""
    for keyword in call.keywords:
        if keyword.arg is not None and keyword.arg in names:
            return keyword.arg, keyword.value
    if position is not None and position < len(call.args) and not any(isinstance(a, ast.Starred) for a in call.args):
        return names[0], call.args[position]
    return None


def _default(text: str, value: object) -> str:
    shown = f"{value:g}" if isinstance(value, float) else str(value)
    return f"{text} is {shown} by default in this file"


def _smoothing(loss: Loss, smoothing: ast.expr | None, file: _File) -> tuple[str, str, float | None]:
    """The state of the smoothing of a call ("set", "open" or "off"), what the file says about it, and the
    default of an open value."""
    if smoothing is None:
        if loss.default > 0:
            return "set", f"{loss.smoothing} is {loss.default:g} when it is not passed", None
        return "off", "", None
    kind, value, certain = file.read(smoothing)
    if kind not in ("number", "none", "truth"):
        return "open", "", None
    amount = value if isinstance(value, float) else 0.0
    if not certain:
        return "open", _default(ast.unparse(smoothing), value), amount
    return ("set" if amount > 0 else "off"), "", None


def _weight(loss: Loss, weight: ast.expr | None, file: _File) -> tuple[str, str]:
    """The state of the weight of a call ("set", "open" or "off") and what the file says about it."""
    if weight is None:
        return "off", ""
    kind, value, certain = file.read(weight)
    text = ast.unparse(weight)
    if kind == "mixed":
        return "open", f"{text} can be None"
    if loss.weight_is == "per class" and kind == "number":
        return "off", ""  # one number for every class is not a class weight
    neutral = kind == "none" or (kind == "truth" and value is False)
    neutral = neutral or (kind == "number" and value == 1 and "pos_weight" in loss.weight)  # a pos_weight of 1
    if kind in ("number", "none", "truth") and not certain:
        return "open", _default(text, value)
    if neutral:
        return "off", ""
    if loss.weight_is == "a switch" and kind != "truth":
        return "open", ""
    if loss.weight_is == "per class" and kind != "sequence":
        return "open", f"it matters when {loss.weight[0]} holds one weight per class"
    return "set", ""


def _shorten(text: str, limit: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _calls(node: ast.AST, file: _File) -> tuple[Loss, ast.Call, str, bool] | None:
    """The loss that a node calls or configures: (the loss, its arguments, its full name, by position or not)."""
    if isinstance(node, ast.Call):
        resolved = file.resolve(node.func)
        if resolved is not None:
            loss = _loss(resolved)
            if loss is not None:
                return loss, node, resolved, True
            if resolved == "functools.partial" and node.args:  # partial(F.cross_entropy, weight=w, ...)
                inner = file.resolve(node.args[0])
                loss = _loss(inner) if inner is not None else None
                if loss is not None and inner is not None:
                    return loss, ast.Call(func=node.args[0], args=node.args[1:], keywords=node.keywords), inner, True
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            kind = next((k.value for k in node.keywords if k.arg == "type"), None)
            if isinstance(kind, ast.Constant) and kind.value in CONFIGURED:
                return CONFIGURED[kind.value], node, f"{kind.value} (in a configuration)", False
    elif isinstance(node, ast.Dict):
        entries = {k.value: v for k, v in zip(node.keys, node.values, strict=True) if isinstance(k, ast.Constant)}
        kind = entries.get("type")
        if isinstance(kind, ast.Constant) and kind.value in CONFIGURED and None not in node.keys:
            keywords = [ast.keyword(arg=k, value=v) for k, v in entries.items() if isinstance(k, str)]
            call = ast.Call(func=ast.Name(id="dict", ctx=ast.Load()), args=[], keywords=keywords)
            return CONFIGURED[kind.value], call, f"{kind.value} (in a configuration)", False
    return None


def _find(unit: _Unit, file: _File, path: str) -> Iterator[Finding]:
    for node in ast.walk(unit.tree):
        called = _calls(node, file)
        if called is None:
            continue
        loss, call, function, positional = called
        weight = _argument(call, loss.weight, loss.weight_at if positional else None)
        smoothing = _argument(call, (loss.smoothing,), loss.smoothing_at if positional else None)
        if (weight is None or smoothing is None) and any(k.arg is None for k in call.keywords):
            continue  # the rest of the arguments comes from a dictionary that the scan cannot read
        weight_state, about_weight = _weight(loss, weight[1] if weight else None, file)
        smoothing_state, about_smoothing, by_default = _smoothing(loss, smoothing[1] if smoothing else None, file)
        first = getattr(node, "lineno", 1)
        last = getattr(node, "end_lineno", None) or first
        if any(IGNORE in line for line in unit.lines[first - 1 : last]):
            continue
        said = f"{smoothing[0]}={ast.unparse(smoothing[1])}" if smoothing else ""
        if not smoothing and loss.default > 0:
            said = f"{loss.smoothing}={loss.default:g}"
        yield Finding(
            path=path,
            line=first,
            library=loss.library,
            function=function,
            weight=_shorten(f"{weight[0]}={ast.unparse(weight[1])}", 80) if weight else "",
            smoothing=_shorten(said, 80),
            weight_state=weight_state,
            smoothing_state=smoothing_state,
            smoothing_default=by_default,
            remark="; ".join(text for text in (about_smoothing, about_weight) if text),
            source=_shorten(unit.lines[first - 1]) if first <= len(unit.lines) else "",
            cell=unit.cell,
        )


# ------------------------------------------------------------------------------------------- files


def _parse(text: str | bytes) -> ast.AST | None:
    try:
        with warnings.catch_warnings():  # what Python warns about in the file is not a matter of the scan
            warnings.simplefilter("ignore")
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _python_lines(text: str) -> str:
    """The text with the lines that a notebook hands to the shell or to IPython (`!pip install ...`,
    `%matplotlib inline`) replaced by `pass`, so that every other line keeps its number."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            lines[i] = line[: len(line) - len(stripped)] + "pass"
    return "\n".join(lines)


def _python_cell(magic: str) -> bool:
    """Whether a cell that begins with this cell magic holds Python: the magic runs the cell as Python, or writes
    it to a file whose name ends in .py."""
    name, _, rest = magic[2:].partition(" ")
    if name in _CELL_MAGICS_OVER_PYTHON:
        return True
    words = rest.split()
    return name in ("writefile", "file") and bool(words) and words[-1].strip("'\"").endswith(".py")


def _cells(notebook: object) -> Iterator[str]:
    """The source of every code cell of a notebook, with the lines that are not Python replaced by `pass`."""
    if not isinstance(notebook, dict):
        return
    cells = notebook.get("cells")
    if cells is None:  # the older layout keeps the cells in worksheets
        sheets = notebook.get("worksheets")
        cells = [c for sheet in (sheets if isinstance(sheets, list) else []) for c in sheet.get("cells") or []]
    for cell in cells if isinstance(cells, list) else []:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", cell.get("input", ""))
        text = "".join(str(part) for part in source) if isinstance(source, list) else str(source)
        first = next((line.strip() for line in text.split("\n") if line.strip()), "")
        if first.startswith("%%") and not _python_cell(first):
            yield ""  # a cell in another language keeps its number
            continue
        yield _python_lines(text)


def _units(text: str | bytes, notebook: bool) -> list[_Unit] | None:
    """The parsed pieces of a file, or None when nothing of it could be parsed."""
    if not notebook:
        decoded = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text
        tree = _parse(text)
        if tree is None:  # a notebook that was saved as a script keeps its lines for the shell
            tree = _parse(_python_lines(decoded))
        return None if tree is None else [_Unit(tree, decoded.splitlines())]
    try:
        loaded = json.loads(text)
    except (ValueError, RecursionError):
        return None
    units: list[_Unit] = []
    count = 0
    for number, source in enumerate(_cells(loaded), start=1):
        count += 1
        tree = _parse(source) if source.strip() else None
        if tree is not None:
            units.append(_Unit(tree, source.splitlines(), cell=number))
    return units if units or count == 0 else None


def scan_source(
    source: str | bytes, path: str = "<source>", notebook: bool = False, every: bool = False
) -> list[Finding]:
    """The calls in Python source (or in the text of a notebook) that pass a weight and label smoothing to the
    same loss, in the order of the file.  With `every=True`: every call of a listed loss, also with one of the two
    alone or with neither.  Raises SyntaxError when nothing of the source can be parsed."""
    units = _units(source, notebook)
    if units is None:
        raise SyntaxError(f"{path} could not be parsed")
    file = _File(units)
    found = [finding for unit in units for finding in _find(unit, file, path) if every or finding.passes_both]
    return sorted(found, key=lambda f: (f.cell or 0, f.line))


def scan_file(path: str | Path, every: bool = False) -> list[Finding]:
    """`scan_source` on a file: Python source, or a notebook when the name ends in `.ipynb`."""
    path = Path(path)
    return scan_source(path.read_bytes(), str(path), notebook=path.suffix == ".ipynb", every=every)


def _files(paths: Iterable[str | Path]) -> Iterator[Path]:
    for given in paths:
        path = Path(given)
        if path.is_dir():
            stack = [path]
            while stack:
                directory = stack.pop()
                entries = sorted(directory.iterdir())
                for entry in entries:
                    if entry.is_file() and entry.suffix in (".py", ".ipynb"):
                        yield entry
                for entry in reversed(entries):
                    skipped = entry.name.startswith(".") or entry.name in _SKIPPED_DIRECTORIES
                    skipped = skipped or (entry / "pyvenv.cfg").is_file()  # a virtual environment
                    if entry.is_dir() and not skipped and not entry.is_symlink():
                        stack.append(entry)
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(f"{path} does not exist")


def scan_paths(paths: Iterable[str | Path]) -> Scan:
    """Scan files and directories.  A directory is searched for `.py` and `.ipynb` files; hidden directories,
    virtual environments, `node_modules` and `site-packages` are left out.  Raises FileNotFoundError for a path
    that does not exist."""
    result = Scan()
    for path in _files(paths):
        try:
            result.findings.extend(scan_file(path))
            result.files.append(str(path))
        except (SyntaxError, OSError):
            result.unreadable.append(str(path))
    return result

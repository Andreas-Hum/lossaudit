"""`lossaudit.scan`.  What each call is read as is written out by hand here, from the signatures of the libraries;
none of it is taken from the scanner's own output."""

import importlib
import inspect
import json
import re
import textwrap
import warnings
from pathlib import Path

import pytest

from lossaudit.__main__ import main
from lossaudit.scan import LOSSES, scan_file, scan_paths, scan_source

REPOSITORY = Path(__file__).resolve().parents[1]


def read(source, **options):
    return scan_source(textwrap.dedent(source), **options)


def found(source, **options):
    """Of every reported call: (its line, whether both are set where it is written)."""
    return [(finding.line, finding.sets_both) for finding in read(source, **options)]


def test_a_weight_and_smoothing_in_one_call():
    source = """\
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        a = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
        b = nn.CrossEntropyLoss(weight=w)
        c = nn.CrossEntropyLoss(label_smoothing=0.1)
        d = nn.CrossEntropyLoss(weight=w, label_smoothing=0.0)
        e = nn.CrossEntropyLoss(weight=None, label_smoothing=0.1)
        f = F.cross_entropy(z, y, weight=w, label_smoothing=0.1)
        g = torch.nn.functional.cross_entropy(z, y, w, label_smoothing=0.2)
        h = nn.CrossEntropyLoss(w, None, -100, None, "mean", 0.1)
    """
    # lines 6 to 9 have one of the two alone, or one of them switched off.  In line 11 the weight is the third
    # argument of cross_entropy, in line 12 the first of CrossEntropyLoss and the smoothing the sixth.
    findings = read(source)
    assert [(finding.line, finding.sets_both) for finding in findings] == [
        (5, True),
        (10, True),
        (11, True),
        (12, True),
    ]
    assert findings[0].function == "torch.nn.CrossEntropyLoss" and findings[0].library == "PyTorch"
    assert findings[1].function == "torch.nn.functional.cross_entropy"
    assert (findings[0].weight, findings[0].smoothing) == ("weight=w", "label_smoothing=0.1")
    assert (findings[2].weight, findings[2].smoothing) == ("weight=w", "label_smoothing=0.2")
    assert (findings[3].weight, findings[3].smoothing) == ("weight=w", "label_smoothing=0.1")
    assert str(findings[0]) == (
        "<source>:5: torch.nn.CrossEntropyLoss sets weight and label_smoothing together\n"
        "    a = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)"
    )
    # with every=True the calls with one of the two, or with neither, are returned as well
    every = read(source, every=True)
    assert [finding.line for finding in every] == [5, 6, 7, 8, 9, 10, 11, 12]
    states = {finding.line: (finding.weight_state, finding.smoothing_state) for finding in every}
    assert states[6] == ("set", "off") and states[7] == ("off", "set")
    assert states[8] == ("set", "off") and states[9] == ("off", "set")
    assert [finding.passes_both for finding in every] == [True, False, False, False, False, True, True, True]


def test_values_that_the_file_leaves_open():
    source = """\
        import argparse
        import torch.nn as nn

        parser = argparse.ArgumentParser()
        parser.add_argument("--label-smoothing", type=float, default=0.1)
        parser.add_argument("--balanced", action="store_true")
        args = parser.parse_args()
        SMOOTH, EPOCHS = 0.1, 30


        def build(weight=None, label_smoothing=0.0):
            return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)


        a = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
        b = nn.CrossEntropyLoss(weight=w if args.balanced else None, label_smoothing=SMOOTH)
        c = nn.CrossEntropyLoss(weight=w, label_smoothing=SMOOTH)
        d = nn.CrossEntropyLoss(weight=w, label_smoothing=config.get("label_smoothing", 0.05))
        e = nn.CrossEntropyLoss(weight=options.get("weight"), label_smoothing=0.1)
        f = nn.CrossEntropyLoss(weight=w, label_smoothing=smoothing_from_somewhere_else)
    """
    findings = read(source)
    # a parameter, an option and the default of .get() can be given another value when the code runs, so they are
    # open; SMOOTH is assigned once to a number, so line 17 sets both
    assert [(finding.line, finding.weight_state, finding.smoothing_state) for finding in findings] == [
        (12, "open", "open"),
        (15, "set", "open"),
        (16, "open", "set"),
        (17, "set", "set"),
        (18, "set", "open"),
        (19, "open", "set"),
        (20, "set", "open"),
    ]
    assert [finding.sets_both for finding in findings] == [False, False, False, True, False, False, False]
    assert findings[0].remark == "label_smoothing is 0 by default in this file; weight is None by default in this file"
    assert findings[1].remark == "args.label_smoothing is 0.1 by default in this file"
    assert findings[2].remark == "w if args.balanced else None can be None"
    assert findings[4].remark == "config.get('label_smoothing', 0.05) is 0.05 by default in this file"
    assert findings[5].remark == "options.get('weight') is None by default in this file"
    assert findings[6].remark == ""
    assert [finding.smoothing_default for finding in findings] == [0.0, 0.1, None, None, 0.05, None, None]
    assert str(findings[1]).endswith("\n    note: args.label_smoothing is 0.1 by default in this file")


def test_a_weight_that_can_be_none_behind_a_name():
    source = """\
        import torch.nn as nn

        balanced = w if args.balanced else None
        moved = CLASS_WEIGHTS.to(device) if CLASS_WEIGHTS is not None else None
        nested = w if first else (v if second else None)
        either = w if first else v

        a = nn.CrossEntropyLoss(weight=balanced, label_smoothing=0.1)
        b = nn.CrossEntropyLoss(weight=moved, label_smoothing=0.1)
        c = nn.CrossEntropyLoss(weight=nested, label_smoothing=0.1)
        d = nn.CrossEntropyLoss(weight=either, label_smoothing=0.1)
        e = nn.CrossEntropyLoss(weight=w if first else (v if second else None), label_smoothing=0.1)


        class Criterion(nn.Module):
            def __init__(self, class_weights=None):
                super().__init__()
                self.class_weights = class_weights

            def forward(self, scores, labels):
                weights = self.class_weights.to(scores.device) if self.class_weights is not None else None
                return nn.functional.cross_entropy(scores, labels, weight=weights, label_smoothing=0.1)
    """
    findings = read(source)
    # a conditional with None as one branch can be None, whether it is written in the call or assigned to a name that
    # the call reads; in line 11 both branches are values
    assert [(finding.line, finding.weight_state, finding.sets_both) for finding in findings] == [
        (8, "open", False),
        (9, "open", False),
        (10, "open", False),
        (11, "set", True),
        (12, "open", False),
        (22, "open", False),
    ]
    assert findings[0].remark == "balanced can be None"
    assert findings[5].remark == "weights can be None"


def test_a_default_behind_a_name_or_a_conversion():
    source = """\
        import torch.nn as nn

        SMOOTH = 0.08
        smoothing = config["training"].get("label_smoothing", 0.05)
        converted = float(config.get("label_smoothing", 0.0))
        fallen_back = float(getattr(args, "label_smoothing", 0.0) or 0.0)
        weights = config.get("class_weights")

        a = nn.CrossEntropyLoss(weight=w, label_smoothing=smoothing)
        b = nn.CrossEntropyLoss(weight=w, label_smoothing=converted)
        c = nn.CrossEntropyLoss(weight=w, label_smoothing=fallen_back)
        d = nn.CrossEntropyLoss(weight=w, label_smoothing=float(config.get("label_smoothing", 0.1)))
        e = nn.CrossEntropyLoss(weight=w, label_smoothing=float(SMOOTH))
        f = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    """
    findings = read(source)
    # the default of .get() or getattr() is read through the name it is assigned to, through float() and through
    # `or`, as it is read where it stands in the call; float(SMOOTH) is the number that SMOOTH is assigned once
    states = [(f.line, f.weight_state, f.smoothing_state, f.smoothing_default) for f in findings]
    assert states == [
        (9, "set", "open", 0.05),
        (10, "set", "open", 0.0),
        (11, "set", "open", 0.0),
        (12, "set", "open", 0.1),
        (13, "set", "set", None),
        (14, "open", "set", None),
    ]
    assert findings[0].remark == "smoothing is 0.05 by default in this file"
    assert findings[3].remark == "float(config.get('label_smoothing', 0.1)) is 0.1 by default in this file"
    assert findings[5].remark == "weights is None by default in this file"


def test_options_that_are_kept_in_a_namespace():
    source = """\
        import argparse
        from types import SimpleNamespace

        import torch.nn as nn

        CFG = SimpleNamespace(label_smooth=0.05, epochs=30)
        args = argparse.Namespace(smoothing=0.0)

        a = nn.CrossEntropyLoss(weight=w, label_smoothing=CFG.label_smooth)
        b = nn.CrossEntropyLoss(weight=w, label_smoothing=args.smoothing)
    """
    findings = read(source)
    # an entry of a namespace is a default, like an entry of a dictionary: it can be given another value elsewhere
    assert [(f.line, f.smoothing_state, f.smoothing_default) for f in findings] == [
        (9, "open", 0.05),
        (10, "open", 0.0),
    ]
    assert findings[0].remark == "CFG.label_smooth is 0.05 by default in this file"


def test_a_value_is_looked_up_where_the_call_stands():
    source = """\
        import torch.nn as nn


        def first(weight, label_smoothing=0.1):
            return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)


        def second(weight=None, label_smoothing=0.0):
            return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)


        class Criterion(nn.Module):
            def __init__(self, weights, smoothing=0.2):
                super().__init__()
                self.weights = weights
                self.smoothing = smoothing

            def forward(self, scores, labels):
                return nn.functional.cross_entropy(scores, labels, weight=self.weights, label_smoothing=self.smoothing)
    """
    findings = read(source)
    assert [finding.line for finding in findings] == [5, 9, 19]
    # the defaults of one function say nothing about the call in another
    assert findings[0].remark == "label_smoothing is 0.1 by default in this file"
    assert findings[1].remark == "label_smoothing is 0 by default in this file; weight is None by default in this file"
    # self.smoothing is what __init__ stores, and that is its parameter with the default 0.2
    assert findings[2].remark == "self.smoothing is 0.2 by default in this file"
    assert (findings[2].weight_state, findings[2].smoothing_state) == ("set", "open")


def test_a_parameter_is_not_followed_to_where_the_function_is_called():
    source = """\
        import torch.nn as nn

        def make(weight, smoothing):
            a = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
            b = nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
            return a, b

        make(None, 0.2)
    """
    findings = read(source)
    # a limit that the README states: the scan does not see what the caller gives, here no weight at all
    assert [(f.line, f.weight_state, f.smoothing_state, f.smoothing_default) for f in findings] == [
        (4, "set", "set", None),
        (5, "set", "open", None),
    ]


def test_a_buffer_that_a_module_registers():
    source = """\
        import torch.nn as nn
        import torch.nn.functional as F


        class Balanced(nn.Module):
            def __init__(self, class_weights=None, smoothing=0.1):
                super().__init__()
                self.register_buffer("class_weights", class_weights)
                self.smoothing = smoothing

            def forward(self, scores, labels):
                return F.cross_entropy(scores, labels, weight=self.class_weights, label_smoothing=self.smoothing)


        class Weighted(nn.Module):
            def __init__(self, counts):
                super().__init__()
                self.register_buffer(name="class_weights", tensor=1.0 / counts, persistent=False)

            def forward(self, scores, labels):
                return F.cross_entropy(scores, labels, weight=self.class_weights, label_smoothing=0.1)
    """
    findings = read(source)
    # register_buffer("name", value) makes self.name.  In the first class the value is a parameter whose default is
    # None, in the second it is computed
    assert [(finding.line, finding.weight_state, finding.smoothing_state) for finding in findings] == [
        (12, "open", "open"),
        (21, "set", "set"),
    ]
    assert findings[0].remark == (
        "self.smoothing is 0.1 by default in this file; self.class_weights is None by default in this file"
    )


def test_a_name_is_resolved_through_the_imports():
    renamed = """\
        from functools import partial
        from torch.nn import CrossEntropyLoss as CE
        from torch.nn.functional import cross_entropy

        from .losses import DiceCELoss

        a = CE(weight=w, label_smoothing=0.1)
        b = partial(cross_entropy, weight=w, label_smoothing=0.1)
        c = DiceCELoss(weight=w, label_smoothing=0.1)
    """
    # DiceCELoss comes from the project's own package here, so it is not known to be MONAI's
    assert found(renamed) == [(7, True), (8, True)]

    own = """\
        import torch.nn as nn


        class CrossEntropyLoss(nn.Module):
            def __init__(self, weight=None, label_smoothing=0.0):
                super().__init__()


        a = CrossEntropyLoss(weight=w, label_smoothing=0.1)
        b = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    """
    assert found(own) == [(10, True)]

    # `nn` and `F` are taken as PyTorch's in a file that never binds them
    assert found("loss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n") == [(1, True)]
    assert found("loss = F.cross_entropy(z, y, weight=w, label_smoothing=0.1)\n") == [(1, True)]
    # but not when the file binds the name itself, or imports a library that has calls of the same names
    assert found("nn = my_layers()\nloss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n") == []
    assert found("import mindspore.nn as nn\nloss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n") == []
    assert found("import paddle\nloss = F.cross_entropy(z, y, weight=w, label_smoothing=0.1)\n") == []
    # the fix of this package is called with both on purpose
    fixed = "import lossaudit\nloss = lossaudit.fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n"
    assert found(fixed) == []


def test_the_other_libraries():
    source = """\
        import keras
        import tensorflow as tf
        import timm.loss
        import segmentation_models_pytorch as smp
        from monai.losses import DiceCELoss
        from mmpretrain.models import LabelSmoothLoss
        from pytorch_toolbelt.losses import SoftBCEWithLogitsLoss

        a = keras.losses.CategoricalFocalCrossentropy(alpha=[1.0, 1.0, 30.0], label_smoothing=0.1)
        b = keras.losses.CategoricalFocalCrossentropy(alpha=0.25, label_smoothing=0.1)
        c = keras.losses.BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.25, label_smoothing=0.1)
        d = keras.losses.BinaryFocalCrossentropy(alpha=0.25, label_smoothing=0.1)
        e = tf.keras.losses.CategoricalFocalCrossentropy(alpha=class_weights, label_smoothing=0.1)
        f = timm.loss.BinaryCrossEntropy(pos_weight=w)
        g = timm.loss.BinaryCrossEntropy(smoothing=0.0, pos_weight=w)
        h = timm.loss.create_classification_loss("bce", multi_label=True, smoothing=0.1, pos_weight=w)
        i = timm.loss.create_classification_loss("bce", multi_label=True, pos_weight=w)
        j = DiceCELoss(softmax=True, weight=w, label_smoothing=0.1)
        k = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=w)
        l = smp.losses.SoftBCEWithLogitsLoss(pos_weight=w)
        m = smp.losses.SoftCrossEntropyLoss(smooth_factor=0.1)
        n = SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=w)
        o = LabelSmoothLoss(label_smooth_val=0.1, class_weight=[1.0, 1.0, 30.0])
        p = LabelSmoothLoss(0.1, mode="multi_label", pos_weight=[5.0, 5.0])
        q = LabelSmoothLoss(label_smooth_val=0.1)
    """
    findings = read(source)
    by_line = {finding.line: finding for finding in findings}
    # not reported: one number for alpha is not a class weight (10); class balancing is off by default (12); the
    # smoothing is zero (15) or not passed where the default is none (17, 20); the loss takes no weight (21, 25)
    assert sorted(by_line) == [9, 11, 13, 14, 16, 18, 19, 22, 23, 24]
    assert all(finding.sets_both for finding in findings if finding.line != 13)
    # alpha is a name there: whether it holds one weight per class is not written in the file
    assert (
        by_line[13].weight_state == "open" and by_line[13].remark == "it matters when alpha holds one weight per class"
    )
    # timm's BinaryCrossEntropy smooths by 0.1 unless told otherwise
    assert by_line[14].smoothing == "smoothing=0.1" and by_line[14].remark == "smoothing is 0.1 when it is not passed"
    assert by_line[9].function == "keras.losses.CategoricalFocalCrossentropy"
    assert by_line[13].function == "tensorflow.keras.losses.CategoricalFocalCrossentropy"
    assert by_line[24].smoothing == "label_smooth_val=0.1" and by_line[24].weight == "pos_weight=[5.0, 5.0]"
    libraries = {finding.line: finding.library for finding in findings}
    assert libraries == {
        9: "Keras",
        11: "Keras",
        13: "Keras",
        14: "timm",
        16: "timm",
        18: "MONAI",
        19: "segmentation_models_pytorch",
        22: "pytorch_toolbelt",
        23: "mmpretrain",
        24: "mmpretrain",
    }


def test_a_configuration_of_mmpretrain():
    source = """\
        model = dict(
            head=dict(loss=dict(type='LabelSmoothLoss', label_smooth_val=0.1, class_weight=[1.0, 2.0, 30.0])),
        )
        other = {'type': 'LabelSmoothLoss', 'label_smooth_val': 0.1, 'mode': 'multi_label', 'pos_weight': [5.0]}
        plain = dict(type='LabelSmoothLoss', label_smooth_val=0.1)
        not_a_loss = dict(type='ResNet', depth=50)
    """
    findings = read(source)
    assert [(finding.line, finding.sets_both, finding.library) for finding in findings] == [
        (2, True, "mmpretrain"),
        (4, True, "mmpretrain"),
    ]


def test_the_ignore_comment_and_arguments_from_a_dictionary():
    source = """\
        import torch.nn as nn

        a = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)  # lossaudit: ignore
        b = nn.CrossEntropyLoss(
            weight=w,
            label_smoothing=0.1,  # lossaudit: ignore (the weights are within a factor of two)
        )
        c = nn.CrossEntropyLoss(weight=w, **options)
        d = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1, **options)
        e = nn.CrossEntropyLoss(**options)
    """
    # in lines 8 and 10 the smoothing may or may not be in `options`: the scan does not guess
    assert found(source) == [(9, True)]
    assert [finding.line for finding in read(source, every=True)] == [9]


def notebook(*cells):
    listed = [{"cell_type": kind, "source": source.splitlines(keepends=True)} for kind, source in cells]
    return json.dumps({"cells": listed, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def test_a_notebook():
    text = notebook(
        ("markdown", "# Training\nnn.CrossEntropyLoss(weight=w, label_smoothing=0.1)"),
        ("code", "import torch.nn as nn\nSMOOTH = 0.1\n"),
        (
            "code",
            "%matplotlib inline\n!pip install timm\nloss = nn.CrossEntropyLoss(weight=w, label_smoothing=SMOOTH)\n",
        ),
        ("code", "%%bash\necho nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n"),
        ("code", "this is not Python (\n"),
        ("code", "other = nn.CrossEntropyLoss(weight=w, label_smoothing=args.smoothing)"),
    )
    findings = scan_source(text, "train.ipynb", notebook=True)
    # code cells are counted from 1; the names of one cell are known in the next; a cell that is not Python (a shell
    # cell, a cell that does not parse) is passed over
    assert [(finding.cell, finding.line, finding.sets_both) for finding in findings] == [(2, 3, True), (5, 1, False)]
    assert findings[0].where == "train.ipynb: cell 2, line 3"
    with pytest.raises(SyntaxError):
        scan_source("not a notebook", "broken.ipynb", notebook=True)
    with pytest.raises(SyntaxError):
        scan_source("def broken(:\n", "broken.py")


def test_a_notebook_cell_that_writes_a_python_file():
    lines = "import torch.nn as nn\nloss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n"
    text = notebook(
        ("code", "%%writefile train.py\n" + lines),
        ("code", "%%writefile -a 'src/my losses.py'\n" + lines),
        ("code", "%%file model.py\n" + lines),
        ("code", "%%writefile notes.txt\n" + lines),
        ("code", "%%writefile\n" + lines),
    )
    findings = scan_source(text, "train.ipynb", notebook=True)
    # the first three cells write a file whose name ends in .py, so they hold Python, and a call keeps its line in
    # the cell; what is written to another file, or to no file, is passed over
    assert [(finding.cell, finding.line, finding.sets_both) for finding in findings] == [
        (1, 3, True),
        (2, 3, True),
        (3, 3, True),
    ]


def test_a_script_that_keeps_the_lines_of_a_notebook():
    source = (
        "%%writefile train.py\n"
        "!pip install timm\n"
        "import torch.nn as nn\n"
        "%matplotlib inline\n"
        "if True:\n"
        "    !nvidia-smi\n"
        "loss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n"
    )
    # a notebook that was saved as a script still has its lines for the shell and for IPython, which are not Python;
    # they are passed over, and the call keeps its line
    assert [(finding.line, finding.sets_both) for finding in scan_source(source, "train.py")] == [(7, True)]
    assert [(finding.line, finding.sets_both) for finding in scan_source(source.encode(), "train.py")] == [(7, True)]
    # a file that cannot be parsed for another reason is refused as before
    with pytest.raises(SyntaxError):
        scan_source("!pip install timm\ndef broken(:\n", "broken.py")


def test_the_warnings_of_a_scanned_file_are_not_passed_on():
    # Python warns about "\s" in a string that is not raw.  That is a matter of the file, not of the scan
    source = 'import re\nimport torch.nn as nn\nspaces = re.compile("\\s+")\n' + BOTH
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert [finding.line for finding in scan_source(source)] == [5]
    assert caught == []


BOTH = "import torch.nn as nn\nloss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)\n"
CLEAN = "import torch.nn as nn\nloss = nn.CrossEntropyLoss(weight=w)\n"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "train.py").write_text(BOTH)
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "model.py").write_text(CLEAN)
    (tmp_path / "package" / "explore.ipynb").write_text(notebook(("code", BOTH)))
    (tmp_path / "package" / "broken.py").write_text("def broken(:\n")
    (tmp_path / "notes.txt").write_text(BOTH)
    for skipped in (".venv", "env", ".git", "node_modules"):
        (tmp_path / skipped / "lib").mkdir(parents=True)
        (tmp_path / skipped / "lib" / "copy.py").write_text(BOTH)
    (tmp_path / "env" / "pyvenv.cfg").write_text("home = /usr/bin\n")
    return tmp_path


def test_files_and_directories(project):
    result = scan_paths([project])
    # two Python files and one notebook are read, the files of a directory before its subdirectories; the text
    # file, the hidden directories, the virtual environment (a directory with pyvenv.cfg) and node_modules are left
    # out; the file that does not parse is named
    assert [Path(name).name for name in result.files] == ["train.py", "explore.ipynb", "model.py"]
    assert [Path(name).name for name in result.unreadable] == ["broken.py"]
    assert [(Path(finding.path).name, finding.cell, finding.line) for finding in result.findings] == [
        ("train.py", None, 2),
        ("explore.ipynb", 1, 2),
    ]
    # a file or a directory that is named is read whatever it is called and wherever it lies
    named = scan_paths([project / ".venv" / "lib" / "copy.py", project / "notes.txt", project / "env"])
    assert len(named.findings) == 3
    assert scan_file(project / "train.py")[0].line == 2
    with pytest.raises(FileNotFoundError):
        scan_paths([project / "missing.py"])


def test_the_command(project, capsys):
    assert main(["scan", str(project / "train.py"), str(project / "package" / "model.py")]) == 1
    out = capsys.readouterr().out
    assert f"{project / 'train.py'}:2: torch.nn.CrossEntropyLoss sets weight and label_smoothing together" in out
    assert "1 call in 1 of 2 files passes a class weight and label smoothing to the same loss." in out
    assert "\nBoth are set where the call is written.\n" in out

    assert main(["scan", str(project / "package" / "model.py")]) == 0
    out = capsys.readouterr().out
    assert out == "No call passes a class weight and label smoothing to the same loss (1 file read).\n"

    # a file that does not parse is named, and the scan goes on
    assert main(["scan", str(project)]) == 1
    said = capsys.readouterr()
    assert "1 file could not be parsed" in said.err and "broken.py" in said.err
    assert "2 calls in 2 of 3 files pass a class weight and label smoothing to the same loss." in said.out
    assert "\nIn all of them both are set as written.\n" in said.out

    # nothing to read: a missing path, a directory without Python, a file that does not parse
    assert main(["scan", str(project / "missing.py")]) == 2
    assert "does not exist" in capsys.readouterr().err
    (project / "documents").mkdir()
    assert main(["scan", str(project / "documents")]) == 2
    assert "no Python file or notebook could be read" in capsys.readouterr().err
    assert main(["scan", str(project / "package" / "broken.py")]) == 2
    capsys.readouterr()


def test_this_package_is_clean():
    source = REPOSITORY / "src" / "lossaudit"
    assert scan_paths([source]).findings == []
    # the fix hands a weight and a smoothing to PyTorch only when one of the two is off, and says so to the scan
    # with the comment; without the comment that call is reported
    fixes = (source / "fixes.py").read_text(encoding="utf-8")
    assert fixes.count("# lossaudit: ignore") == 1
    reported = scan_source(fixes.replace("# lossaudit: ignore", "#"), "fixes.py")
    assert [finding.function for finding in reported] == ["torch.nn.functional.cross_entropy"]


def test_the_saved_scan_of_the_quickstart_is_current(capsys, monkeypatch):
    monkeypatch.chdir(REPOSITORY)
    assert main(["scan", "examples/quickstart.py"]) == 1
    assert capsys.readouterr().out == (REPOSITORY / "examples" / "output" / "scan.txt").read_text(encoding="utf-8")


def test_every_reported_call_was_measured_in_the_audit():
    """The scan reports a call because the audit found that the call changes the decision.  So for every loss in
    its table, the audit page has a row with that loss, its weight and its smoothing, whose verdict is not "keeps"
    and whose reason is the weighted smoothing mass."""
    measured_as = {  # a call that the audit measured under another name: the class calls the function, or the reverse
        "CrossEntropyLoss": "cross_entropy",
        "categorical_focal_crossentropy": "CategoricalFocalCrossentropy",
        "binary_focal_crossentropy": "BinaryFocalCrossentropy",
    }
    page = (REPOSITORY / "audit" / "README.md").read_text(encoding="utf-8")
    reason = "a weight multiplies labels that carry smoothing mass"
    rows = [line for line in page.splitlines() if line.startswith("| `") and reason in line]  # the rows of calls
    assert len(rows) == 20
    assert all(re.search(r"\*\*(changes|shifted|always positive)\*\*", row) for row in rows)
    for loss in LOSSES:
        name = measured_as.get(loss.name, loss.name)
        for weight in loss.weight:
            fitting = [row for row in rows if f"{name}(" in row and f"{weight}=" in row and f"{loss.smoothing}=" in row]
            assert fitting, f"no row of the audit has {name} with {weight} and {loss.smoothing}"


HOMES = {
    "CrossEntropyLoss": "torch.nn",
    "cross_entropy": "torch.nn.functional",
    "Keras": "keras.losses",
    "timm": "timm.loss",
    "MONAI": "monai.losses",
    "segmentation_models_pytorch": "segmentation_models_pytorch.losses",
    "pytorch_toolbelt": "pytorch_toolbelt.losses",
    "mmpretrain": "mmpretrain.models.losses",
}


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: f"{loss.library}.{loss.name}")
def test_the_table_agrees_with_the_library(loss, monkeypatch):
    """The names, the positions and the default smoothing in the table of the scan, against the signature of the
    call in the library as installed.  PyTorch always is; a library that is not installed is skipped."""
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    home = HOMES.get(loss.name) or HOMES[loss.library]
    try:
        module = importlib.import_module(home)
    except ImportError as err:
        pytest.skip(f"{home} cannot be imported here: {err}")
    parameters = inspect.signature(getattr(module, loss.name)).parameters
    names = list(parameters)
    assert {*loss.weight, loss.smoothing} <= set(names)
    if loss.weight_at is not None:
        assert names[loss.weight_at] == loss.weight[0]
    if loss.smoothing_at is not None:
        assert names[loss.smoothing_at] == loss.smoothing
    default = parameters[loss.smoothing].default
    if default is not inspect.Parameter.empty:
        assert (default or 0.0) == loss.default  # None, as in segmentation_models_pytorch, is no smoothing

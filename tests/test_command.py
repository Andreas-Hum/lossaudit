"""The `lossaudit` command.  The verdicts asserted here follow from closed forms, given in the comments."""

import sys

import pytest

from lossaudit.__main__ import main

WEIGHTS = ["--classes", "3", "--weights", "1", "1", "30", "--samples", "40"]


def run(capsys, *args):
    status = main(list(args))
    said = capsys.readouterr()
    return status, said.out, said.err


def test_the_status_follows_the_verdict(capsys):
    # three classes at smoothing 0.1: a certain input flips above weight ratio 28, and 30 is above it
    status, out, _ = run(capsys, "check", "nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)", *WEIGHTS)
    assert status == 1 and "an input that is certainly class 0 is decided as class 2" in out
    status, out, _ = run(capsys, "check", "lossaudit.fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)", *WEIGHTS)
    assert status == 0 and "verdict: keeps the decision" in out


def test_one_logit(capsys):
    # pos_weight 5 puts the threshold at 1/6; targets smoothed by 0.1 move it to (1/6 - 0.05) / 0.9 = 0.1296
    status, out, _ = run(capsys, "check-binary", "nn.BCEWithLogitsLoss(pos_weight=pos_weight)", "--pos-weight", "5")
    assert status == 0 and "turns positive at label probability 0.1667" in out
    smoothed = (
        "lambda z, y: F.binary_cross_entropy_with_logits(z, 0.9 * y + 0.05, pos_weight=pos_weight, reduction='none')"
    )
    status, out, _ = run(capsys, "check-binary", smoothed, "--pos-weight", "5")
    assert status == 1 and "turns positive at label probability 0.1296" in out
    # the same loss is as intended for someone who means that threshold
    status, out, _ = run(capsys, "check-binary", smoothed, "--pos-weight", "5", "--intended", "0.1296")
    assert status == 0


def test_a_loss_is_found_by_module_and_name(capsys, tmp_path, monkeypatch):
    (tmp_path / "losses_of_mine.py").write_text(
        "import torch\n\n"
        "criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)\n\n\n"
        "class Losses:\n"
        "    soft = staticmethod(lambda z, t: -(t * torch.log_softmax(z, 1)).sum(1))\n"
    )
    monkeypatch.chdir(tmp_path)  # the current directory is searched first
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "losses_of_mine", raising=False)
    quick = ["--classes", "3", "--samples", "40"]
    status, out, _ = run(capsys, "check", "losses_of_mine:criterion", *quick)
    assert status == 0 and "asks for the probabilities themselves: no" in out  # label smoothing keeps the decision only
    status, out, _ = run(capsys, "check", "losses_of_mine:Losses.soft", "--one-hot", *quick)
    assert status == 0 and "asks for the probabilities themselves: yes" in out
    # in an expression a module is named with --import
    status, out, _ = run(capsys, "check", "losses_of_mine.criterion", "--import", "losses_of_mine", *quick)
    assert status == 0


def test_a_refusal_is_said_without_a_traceback(capsys):
    status, out, err = run(capsys, "check", "F.cross_entropy", "--classes", "3")
    assert status == 2 and out == "" and "reduction='none'" in err
    status, out, err = run(capsys, "check", "nn.BCEWithLogitsLoss()", "--classes", "3")
    assert status == 2 and out == "" and err.strip().endswith("pass --one-hot")
    status, out, err = run(capsys, "check", "nn.NLLLoss()", "--classes", "3", "--one-hot")
    assert status == 2 and out == "" and err.strip().endswith("leave out --one-hot")
    status, out, err = run(capsys, "check", "nn.NoSuchLoss()", "--classes", "3")
    assert status == 2 and out == "" and "LOSS could not be read (AttributeError" in err
    status, out, err = run(capsys, "check", "no_such_module_anywhere:criterion", "--classes", "3")
    assert status == 2 and out == "" and "LOSS could not be read (ModuleNotFoundError" in err


def test_version_and_usage(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("lossaudit ")
    with pytest.raises(SystemExit) as stop:  # the number of classes is required
        main(["check", "nn.CrossEntropyLoss()"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit) as stop:  # one weight per class
        main(["check", "nn.CrossEntropyLoss(weight=w)", "--classes", "3", "--weights", "1", "30"])
    assert stop.value.code == 2 and "one weight per class" in capsys.readouterr().err

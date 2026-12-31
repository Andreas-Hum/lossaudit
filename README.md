<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Andreas-Hum/lossaudit/main/docs/logo-dark.svg">
    <img alt="lossaudit" src="https://raw.githubusercontent.com/Andreas-Hum/lossaudit/main/docs/logo-light.svg" width="340">
  </picture>
</h1>

<p align="center"><b>What does your loss function ask for?</b></p>

<p align="center">
  <a href="https://github.com/Andreas-Hum/lossaudit/actions/workflows/ci.yml"><img src="https://github.com/Andreas-Hum/lossaudit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/lossaudit/"><img src="https://img.shields.io/pypi/v/lossaudit.svg?label=PyPI&amp;color=006dad" alt="Version on the Python package index"></a>
  <a href="https://github.com/Andreas-Hum/lossaudit/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10 or newer"></a>
  <a href="https://github.com/Andreas-Hum/lossaudit/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0 or newer"></a>
  <a href="https://github.com/Andreas-Hum/lossaudit/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-MIT-2a78d6.svg" alt="MIT licence"></a>
  <a href="https://docs.astral.sh/ruff/"><img src="https://img.shields.io/badge/code%20style-ruff-261230.svg" alt="Code style: ruff"></a>
  <a href="https://mypy-lang.org/"><img src="https://img.shields.io/badge/types-mypy-2a6db2.svg" alt="Type-checked with mypy"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#the-finding">The finding</a> ·
  <a href="#what-common-losses-ask-for">The audit</a> ·
  <a href="#the-fix">The fix</a> ·
  <a href="#find-it-in-your-code">Scan your code</a> ·
  <a href="#in-your-test-suite">In your tests</a> ·
  <a href="#does-it-show-in-a-trained-model">Trained models</a> ·
  <a href="#what-is-in-the-package">What is in the package</a> ·
  <a href="#limits">Limits</a> ·
  <a href="#citing">Citing</a>
</p>

At every input a classification loss has a best possible answer, and that answer makes a decision: this class or
that one, label present or absent. Training pushes a network towards that answer whatever its architecture.
`lossaudit` computes the answer for any loss written in PyTorch and tells you whether it makes the decision you meant.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Andreas-Hum/lossaudit/main/docs/figure-dark.svg">
    <img alt="Left: the probability a one-logit loss asks for at an input whose label is certainly absent, against pos_weight. With pos_weight alone it is 0 and with the fix it stays below 0.1, but with pos_weight and label smoothing 0.1 together it rises and crosses the decision threshold 0.5 at pos_weight 19. Right: share of test inputs predicted present on rare labels by trained networks. GoEmotions: 14.9% with pos_weight alone, 99.9% with label smoothing 0.1, 16.8% with the fix. ChestMNIST: 23.6%, 100.0% and 23.8%." src="https://raw.githubusercontent.com/Andreas-Hum/lossaudit/main/docs/figure-light.svg" width="830">
  </picture>
</p>
<p align="center"><i>Left: with <code>pos_weight</code> and label smoothing 0.1 together, the loss asks for the
answer "present" at an input whose label is certainly absent, once <code>pos_weight</code> exceeds 19. Right: two
small networks trained with that loss on real data predict "present" on nearly every test input for their rare
labels; with the fix they predict it about as often as with <code>pos_weight</code> alone. Drawn by
<code>docs/figure.py</code>; its numbers are in <code>docs/figure.txt</code>.</i></p>

lossaudit grew out of an audit of 105 loss configurations in PyTorch, Keras, MONAI and timm (December 2026). Most of
them keep the intended decision. One combination does not, and it is present in all four libraries: **class weights
together with label smoothing**. It was afterwards found in three more libraries, segmentation_models_pytorch,
pytorch_toolbelt and mmpretrain. This package contains the check, the finding and a fix. It also contains a second
audit, run with the package itself: [`audit/README.md`][audit] lists what 116 loss calls from eight
libraries ask for. The examples measure the affected calls one by one (`examples/four_libraries.py`,
`examples/more_libraries.py`), and a study on two real multi-label data sets (`studies/multilabel_real_data/`) shows
the effect and the fix in trained networks.

## Highlights

- **One call checks a loss.** `lossaudit.check(loss, num_classes)` minimises the loss at random label distributions
  and at the certain inputs, and reports whether its best answer makes the decision you intend. It takes any loss
  written in PyTorch, your own included, from Python or from the terminal.
- **One finding in seven libraries.** Class weights together with label smoothing change the decision in PyTorch,
  Keras, MONAI, timm, segmentation_models_pytorch, pytorch_toolbelt and mmpretrain. The examples measure each call
  again, and their outputs are saved in `examples/output/`.
- **An audit of 116 loss calls.** [`audit/README.md`][audit] gives the result of the check for 116 calls of
  classification losses from eight libraries. 86 keep the intended decision and 30 change it, each with its reason.
- **A drop-in fix.** The functions in `lossaudit.fixes` are called like their PyTorch namesakes and smooth towards
  1/weight, which keeps the decision at every weight ratio.
- **A scan of your code.** `lossaudit scan` reads Python files and notebooks without running them and lists the
  calls that pass a class weight and label smoothing to the same loss.
- **Found in public code.** In a [survey][survey] of public files on GitHub, 3532 files in 2242 repositories set a
  class weight and a label smoothing above zero in one call.
- **Checked in trained networks.** In a study on two real multi-label data sets, five predictions were written down
  before the test splits were evaluated. All five held in every seed (96 of 96 parts).
- **Tested against mathematics.** The tests compare the package with closed forms and with PyTorch's own losses,
  so the checker is not tested against itself.
- **Small.** One dependency, PyTorch. No data is downloaded and nothing is trained when you run a check.

## Installation

lossaudit needs Python 3.10 or newer and PyTorch 2.0 or newer. It installs from the Python package index:

```sh
pip install lossaudit
```

If PyTorch is not installed yet, install it first as [pytorch.org](https://pytorch.org/get-started/locally/)
describes for your machine. The CPU build is enough. To get the current state of the repository instead of the
latest release, use `pip install git+https://github.com/Andreas-Hum/lossaudit`.

## Quickstart

```python
import torch
import lossaudit

w = torch.tensor([1.0, 1.0, 30.0])  # the third class is rare, so it carries a large weight

library = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
print(lossaudit.check(library, num_classes=3, class_weights=w))
```

```
lossaudit: 3 classes, intended decision = the largest weight x probability
  weights [1, 1, 30]
  decision changed at 4.0% of 598 random label distributions with a clear intended class
    clearest case overturned: p = [0.11, 0.881, 0.009], intended class 1, the loss asks for class 2
  an input that is certainly class 0 is decided as class 2
  an input that is certainly class 1 is decided as class 2
  asks for the weighted probabilities themselves: no (largest gap 0.366)
  checked in single precision (the loss does not compute in double precision)
  verdict: CHANGES THE DECISION
```

An input that is certainly class 0 is asked to be classified as class 2. With the fix in this package:

```python
fixed = lossaudit.fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)
print(lossaudit.check(fixed, num_classes=3, class_weights=w))
```

```
lossaudit: 3 classes, intended decision = the largest weight x probability
  weights [1, 1, 30]
  decision changed at 0.0% of 598 random label distributions with a clear intended class
  inputs that are certainly one class keep that class
  asks for the weighted probabilities themselves: no (largest gap 0.043)
  verdict: keeps the decision
```

Both outputs are copied from `examples/quickstart.py` (saved in `examples/output/quickstart.txt`).

The same check from the terminal:

```sh
lossaudit check "nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)" --classes 3 --weights 1 1 30
```

It prints the first report (without the line on single precision, because the command passes the weights in double
precision) and ends with status 1, so it can stand in a build script. In the expression, `w` holds the `--weights`,
and `torch`, `nn`, `F` and `lossaudit` are imported. A loss in your own code is named as `package.module:name`, for
example `lossaudit check myproject.losses:criterion --classes 10`. `lossaudit check-binary` checks a one-logit loss,
and `lossaudit check --help` lists the options.

## The finding

With class weights `w` and smoothing `ε`, `cross_entropy(weight=w, label_smoothing=ε)` computes, for an example with
label `y` and predicted probabilities `q`,

```
(1 − ε) · w[y] · (−log q[y])  +  (ε / K) · Σ_k w[k] · (−log q[k]).
```

The weight multiplies the smoothing mass as well, so a heavy class receives more of it than a light one. At an input
whose labels have probabilities `p`, this loss is smallest at

```
q[k]  ∝  w[k] · ((1 − ε) · p[k] + ε / K),
```

and the largest `q` is no longer the largest `w[k] · p[k]`. The same holds when the targets are rows of class
probabilities, the form `cross_entropy` takes with mixup and cutmix: PyTorch smooths the rows and then multiplies
them by the weights. Two consequences can be written down exactly.

* **Several classes.** An input that is certainly class `y` is decided as a heavier class `h` once
  `w[h] / w[y]` exceeds `(K(1 − ε) + ε) / ε`. At `ε = 0.1` that is 19 for two classes, 28 for three and 91 for ten.
* **One logit.** With `pos_weight = r` and targets smoothed towards 1/2, the best answer is "present" once the label
  probability exceeds `(1/(1 + r) − ε/2) / (1 − ε)` instead of `1/(1 + r)`. That threshold reaches zero at
  `r = 2/ε − 1`, which is 19 at `ε = 0.1`: from there on the best answer is "present" for every input, also where
  the label is certainly absent. Weighting by negatives over positives gives `r ≥ 19` to every label rarer than 5%.

The same pattern in four libraries, measured by `examples/four_libraries.py` (output in
`examples/output/four_libraries.txt`; torch 2.15.0, keras 3.16.0 on the torch backend, monai 1.6.2, timm 1.0.32;
smoothing 0.1):

| Library call | Decisions changed, weights from 1 to 10 (K = 3, K = 10) | Certain inputs flip at weight ratio (K = 3, K = 10) |
|---|---|---|
| PyTorch `cross_entropy(weight=w, label_smoothing=0.1)` | 2.4%, 1.6% | 28.0, 91.0 |
| Keras `CategoricalFocalCrossentropy(alpha=w, label_smoothing=0.1)` | 2.4%, 1.6% | 28.0, 91.0 |
| MONAI `DiceCELoss(weight=w, label_smoothing=0.1)`, cross-entropy part | 2.4%, 1.6% | 28.0, 91.0 |
| `lossaudit.fixes.cross_entropy(weight=w, label_smoothing=0.1)` | 0.0%, 0.0% | never, never |
| Keras focal loss without its own smoothing, on `fixes.smooth_targets` | 0.0%, 0.0% | never, never |

| One logit: label probability above which the best answer is "present" | r = 5 | r = 18 | r = 20 | r = 100 |
|---|---|---|---|---|
| intended, `1 / (1 + pos_weight)` | 0.1667 | 0.0526 | 0.0476 | 0.0099 |
| timm `create_classification_loss('bce', multi_label=True, smoothing=0.1, pos_weight=r)` | 0.1296 | 0.0029 | every input | every input |
| `lossaudit.fixes.binary_cross_entropy_with_logits(pos_weight=r, label_smoothing=0.1)` | 0.1667 | 0.0526 | 0.0476 | 0.0099 |

"Decisions changed" is the share of label distributions, drawn uniformly at random, at which the loss asks for a
class other than the one with the largest weight × probability. The flip ratios and the thresholds do not depend on
any sampling.

The PyTorch case is the subject of pytorch/pytorch issue 104776 ("torch.nn.CrossEntropyLoss: class weighting changes
label_smoothing"), and the Keras case of keras-team/keras issue 24632.

### Three more libraries

`examples/more_libraries.py` runs the loss code of three further libraries (output in
`examples/output/more_libraries.txt`; segmentation-models-pytorch 0.6.0, pytorch-toolbelt 0.8.0, mmpretrain 1.2.0;
smoothing 0.1). It loads only the files that define these losses from the installed packages. For mmpretrain the
decorator that enters a class in the library's registry is replaced by one that does nothing; the loss code runs
unchanged.

| Several classes | Decisions changed, weights from 1 to 10 (K = 3, K = 10) | Certain inputs flip at weight ratio (K = 3, K = 10) |
|---|---|---|
| mmpretrain `LabelSmoothLoss(label_smooth_val=0.1, class_weight=w)` | 2.4%, 1.6% | 28.0, 91.0 |

| One logit: label probability above which the best answer is "present" | r = 5 | r = 8 | r = 10 | r = 20 | r = 100 |
|---|---|---|---|---|---|
| intended, `1 / (1 + pos_weight)` | 0.1667 | 0.1111 | 0.0909 | 0.0476 | 0.0099 |
| segmentation_models_pytorch `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=r)` | 0.0833 | 0.0139 | every input | every input | every input |
| pytorch_toolbelt `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=r)` | 0.0833 | 0.0139 | every input | every input | every input |
| mmpretrain `LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label', pos_weight=r)` | 0.0833 | 0.0139 | every input | every input | every input |
| `lossaudit.fixes.binary_cross_entropy_with_logits(pos_weight=r, label_smoothing=0.2)` | 0.1667 | 0.1111 | 0.0909 | 0.0476 | 0.0099 |

These three one-logit losses set the targets to `s` and `1 − s`, where timm sets them to `ε/2` and `1 − ε/2`, so the
same number acts twice as strongly. The threshold is `(1/(1 + r) − s) / (1 − 2s)`. It reaches zero at `r = 1/s − 1`,
which is 9 at `s = 0.1`, and from there on the best answer is "present" for every input. Weighting by negatives over
positives gives `r ≥ 9` to every label, or foreground class, with a frequency of at most 10%. The fix moves the same
share of each target, `2s`, to `1/(1 + r)` instead of 1/2.

## What common losses ask for

[`audit/README.md`][audit] gives the result of the check for 116 calls of classification losses from eight
libraries: PyTorch, torchvision, Keras, timm, MONAI, segmentation_models_pytorch, pytorch_toolbelt and mmpretrain.
`audit/audit.py` writes that page, so none of its numbers is typed by hand, and the page lists the version of every
library. 86 of the calls keep the intended decision and 30 change it:

| Why the decision changes | Calls |
|---|---|
| a weight multiplies labels that carry smoothing mass (the finding above) | 20 |
| the weight multiplies the whole term of a class, for absent labels as well as for present ones | 2 |
| one logit per class: the weights act on the odds of each class | 1 |
| by design: asymmetric and distribution-balanced losses move the threshold on purpose | 7 |

What the page adds to the finding:

- In the multi-class focal losses of segmentation_models_pytorch and pytorch_toolbelt, `class_weights` multiply the
  whole term of a class and do not lead to the weighted decision. In the first the decision stays the most probable
  class, as without the weights. In the second it differs from the most probable class at 50.1% of the label
  distributions at 3 classes and at 83.0% at 10.
- With a `pos_weight` per class and `smoothing=0` (its default is 0.1), timm's `BinaryCrossEntropy` on class indices
  picks the class with the largest `w[k] * p[k] / (1 - p[k])`. That is another class than the one with the largest
  `w[k] * p[k]` at 11.2% of the label distributions at 3 classes and at 6.3% at 10.
- Among the 86 calls that keep the decision are softmax cross-entropy with class weights alone and with label
  smoothing alone, one-logit cross-entropy with a `pos_weight` alone and one-logit focal losses with an `alpha`
  alone, in every library that has them. Label smoothing with `class_weight` in Keras `fit()` keeps it as well:
  `fit` multiplies the loss of an example, not the terms of its label.
- On the torch backend, Keras losses compute in single precision inside, also when they are given scores in double
  precision. `check` notices that and checks them in single precision.

Every row is the best possible answer of a loss at one setting of its options, not a trained network. The last
section of the page names what it leaves out.

## The fix

Smooth towards 1/weight instead of uniformly:

```
(1 − ε) · w[y] · (−log q[y])  +  ε · h · Σ_k (−log q[k]),        h = 1 / Σ_j (1 / w[j]).
```

Every class now receives the same weighted smoothing mass `h`. The loss is smallest at
`q[k] ∝ (1 − ε) · w[k] · p[k] + ε · h`, so the largest `q` is the largest `w[k] · p[k]` for every `ε`. No other
smoothing distribution `c` has this property: if `w[i] · c[i]` were larger than `w[j] · c[j]`, a label distribution
that the weights decide narrowly for `j` would be decided against `j`. For one logit the same idea reads: smooth
towards `1 / (1 + pos_weight)` instead of 1/2.

```python
from lossaudit import fixes

loss = fixes.cross_entropy(logits, target, weight=w, label_smoothing=0.1)
loss = fixes.binary_cross_entropy_with_logits(logits, target, pos_weight=r, label_smoothing=0.1)

criterion = fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)
criterion = fixes.BCEWithLogitsLoss(pos_weight=r, label_smoothing=0.1)

targets = fixes.smooth_targets(onehot, w, 0.1)  # for any weighted loss that accepts probability targets
```

The functions take the keyword arguments of their PyTorch namesakes (class-index or probability targets,
`ignore_index`, image-shaped inputs, the three reductions), except the deprecated `size_average` and `reduce`. The
one-logit loss gains `label_smoothing`, which PyTorch's does not have. Without weights, or without smoothing, they
return what PyTorch returns.

## Find it in your code

`lossaudit scan` reads source code and lists the calls that pass a class weight and label smoothing to the same
loss. It parses the files and runs nothing, so it works on a project whose dependencies are not installed. The scan
is newer than version 0.1.0: until the next release it comes with the current state of the repository
(`pip install git+https://github.com/Andreas-Hum/lossaudit`). On one of this repository's examples:

```sh
lossaudit scan examples/quickstart.py
```

```
examples/quickstart.py:10: torch.nn.CrossEntropyLoss sets weight and label_smoothing together
    library = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

1 call in 1 of 1 file passes a class weight and label smoothing to the same loss.
Both are set where the call is written.

With both in use the weight also multiplies the smoothing mass, and the loss stops asking for the weighted
decision (https://github.com/Andreas-Hum/lossaudit#the-finding).  By how much depends on the weights:
`lossaudit check` measures it, and lossaudit.fixes has drop-in replacements for the PyTorch calls.
A call that is meant as it stands is left out when one of its lines carries the comment  # lossaudit: ignore
```

The output is saved in `examples/output/scan.txt`. Python files, notebooks and directories can be named together
(`lossaudit scan train.py notebooks/ src/`). From Python, `lossaudit.scan.scan_paths(paths)` returns the same
findings. The status is 1 when a call is found, so the scan can stand in a build script, or run before each commit
with [pre-commit](https://pre-commit.com), which hands it the changed files:

```yaml
repos:
  - repo: local
    hooks:
      - id: lossaudit-scan
        name: lossaudit scan
        entry: lossaudit scan
        language: system  # the lossaudit that is installed in your environment
        types_or: [python, jupyter]
```

The scan knows the calls that the [audit][audit] measured as changing the decision when a weight and smoothing are
used together: `CrossEntropyLoss` and `cross_entropy` in PyTorch, `CategoricalFocalCrossentropy` and
`BinaryFocalCrossentropy` in Keras with their function forms, `BinaryCrossEntropy` and `create_classification_loss`
in timm, `DiceCELoss` in MONAI, `SoftBCEWithLogitsLoss` in segmentation_models_pytorch and pytorch_toolbelt, and
`LabelSmoothLoss` in mmpretrain, also where it is written as a configuration dictionary.

A call *sets* both when the smoothing is a number above zero and the weight is a value where the call is written.
Otherwise it *is passed* both, and a note says what the file fixes, for example that the smoothing comes from an
option whose default is 0.1. A call with one of the two switched off is not listed: `weight=None`,
`label_smoothing=0.0`, or one number for Keras's `alpha`, which is not a class weight. The scan reads names, not
values, so it cannot tell weights that are nearly equal from weights that differ a hundredfold; `lossaudit check`
measures what a loss with given weights asks for.

## How common it is in public code

The scan was run over the public files that GitHub's code search returned on 2026-12-31 for the losses it knows. Of
10441 files, 6943 hold a call that passes a class weight and label smoothing to the same loss, and in 3532 files of
2242 repositories both are set where the call is written: a weight that is a value and a smoothing above zero. 3495 of
these files come from the search for PyTorch's `CrossEntropyLoss`. Of 60 such calls drawn at random and read one by
one, 59 are as the scan says. The scan as it was run also missed calls, in code that it could not parse and in
notebook cells that begin with a cell magic, which makes the counts lower. Part of what the reading found was
corrected in the scan afterwards; the counts are those of the scan as it was run.

[`survey/README.md`][survey] has the counts for each library, the checks and the limits, and `survey/survey.py` is the
script that wrote it. The main limits: the counts are lower bounds for the phrases that were searched, a public file
is often an exercise or a course project and not a deployed model, and a call does not show how large its weights are,
on which the size of the effect depends.

## In your test suite

A check is one function call, so it fits in a test. Assert that the loss you train with keeps the decision, and pass
the report as the message:

```python
import torch
import lossaudit


def test_loss_keeps_the_decision():
    w = torch.tensor([1.0, 1.0, 30.0])
    loss = lossaudit.fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    report = lossaudit.check(loss, num_classes=3, class_weights=w)
    assert report.keeps_decision, str(report)
```

With `torch.nn.CrossEntropyLoss` in place of the fix, the test fails and its message is the first report in the
quickstart. `check_binary` returns a report with the same `keeps_decision` property, so a one-logit loss is tested
the same way.

## Does it show in a trained model?

In the cases tried, yes: a study on two real multi-label data sets, and a synthetic demonstration.

**Two real data sets** (`studies/multilabel_real_data/`). GoEmotions (Reddit comments, 28 emotion labels) and
ChestMNIST (chest X-rays at 28 × 28 pixels, 14 findings); two small networks trained from random initialisation;
`pos_weight` = negatives / positives; decisions at the usual threshold 0.5. The table is for the labels with
`pos_weight` of at least 30, which are 16 of the 28 and 7 of the 14: the mean over those labels and over five
and three seeds, on the test splits.

| Loss | GoEmotions: predicted "present" | balanced accuracy | ChestMNIST: predicted "present" | balanced accuracy |
|---|---|---|---|---|
| `pos_weight`, no smoothing | 14.9% | 0.754 | 23.6% | 0.710 |
| `pos_weight`, smoothing 0.1 towards 1/2 (timm's call) | 99.9% | 0.501 | 100.0% | 0.500 |
| `pos_weight`, smoothing 0.1 towards 1/(1 + `pos_weight`) (the fix) | 16.8% | 0.759 | 23.8% | 0.711 |
| no `pos_weight`, smoothing 0.1 towards 1/2 | 0.0% | 0.506 | 0.0% | 0.504 |

Five predictions with numeric bounds were written down after a pilot on the validation splits and before the
test splits were evaluated. All five held in every seed on both data sets (96 of 96 parts). One of them is the
dependence on `ε`: at smoothing 0.02 the critical `pos_weight` is 99 instead of 19, and the labels with
`pos_weight` between 30 and 62.7 were released (their share of "present" fell by 0.58 to 0.67), while the labels
above 156.3 stayed at "present" on at least 99.9% of the inputs.

Three things that were not predicted are visible in its tables. Labels below the critical ratio are damaged too:
for `pos_weight` between 12 and 30, balanced accuracy fell from 0.80 to 0.58 and from 0.68 to 0.54. The ranking
of inputs suffers a little: the area under the ROC curve on the affected labels was 0.017 to 0.028 lower under
the libraries' combination. And the fix is not free in every metric: on GoEmotions its mean F1 is 0.012 below
`pos_weight` alone, with balanced accuracy not lower. The study's page gives the protocol, every number and the
limits.

**A synthetic demonstration.** `examples/trained_model.py` trains a small network on synthetic multi-label data:
six labels with base rates from 30% down to 1%, `pos_weight` = negatives / positives, decisions at the threshold
0.5. The three expectations in its docstring were written before its first run. All three held. Its output for
the four rare labels (complete output in `examples/output/trained_model.txt`):

| Share of test inputs predicted "present" | 4% label | 3% label | 2% label | 1% label |
|---|---|---|---|---|
| (a) `pos_weight`, no smoothing | 21.0% | 19.9% | 17.4% | 14.7% |
| (b) `pos_weight`, targets smoothed towards 1/2 | 99.7% | 100.0% | 100.0% | 100.0% |
| (c) `pos_weight`, smoothing towards 1/(1 + `pos_weight`) | 22.1% | 20.5% | 18.5% | 17.2% |

Under (b) the precision of those four labels equals their base rate (0.040, 0.030, 0.020, 0.010): the predictions
carry no information at the threshold. The ranking of inputs changes little: the area under the ROC curve differs
by at most 0.012 between the three losses for every label. So a ranking metric will hardly show the problem, and
a decision at the usual threshold will. `examples/trained_model_timm.py` repeats the run with timm's own loss and
gives the same numbers. This demonstration uses one seed.

## What is in the package

| Call | What it does |
|---|---|
| `lossaudit.check(loss, num_classes, class_weights=None)` | minimises the loss at random label distributions (600 of them up to 100 classes) and at the certain inputs, and compares its decision with the intended one |
| `lossaudit.check_binary(loss, pos_weight=None)` | finds the label probability at which a one-logit loss turns positive |
| `lossaudit.ask(loss, probs)` | returns what the loss asks for at given label probabilities |
| `lossaudit.flip_ratio(make_loss, num_classes)` | smallest weight ratio at which a certain input is decided as the heavy class |
| `lossaudit.fixes` | the drop-in functions above |
| `lossaudit.scan.scan_paths(paths)` | lists the calls in Python files and notebooks that pass a class weight and label smoothing to the same loss, without running the code |

A loss for `check` takes scores `[M, K]` and class indices `[M]` and returns one value per example. Loss objects
with a `reduction` setting are checked with `reduction='none'`; a function that returns a mean is refused with a
hint, because PyTorch's weighted mean rescales the per-example loss. A loss that takes its targets as rows of zeros
and ones `[M, K]`, as losses for soft targets do, is checked with `targets='one_hot'`; handed the wrong form of
targets, `check` names the right one. A loss for `check_binary` takes logits `[M]` and targets `[M]` of zeros and
ones.

`check`, `ask` and `flip_ratio` choose how to minimise by the number of classes: Newton steps from two starts up to
20 classes, and a first-order method from one start above that, or when the loss has no second derivatives.
`method='newton'` or `method='lbfgs'` sets it by hand, and `n_samples` sets the number of label distributions that
`check` draws. A loss that does not accept scores in double precision, or that computes in single precision inside
as Keras losses do, is checked in single precision.

The report of `check` prints as in the quickstart. Its properties `keeps_decision` and `asks_for_probabilities` hold
the two answers, and its fields the numbers behind them (`changed`, `certain_flips`, `gap` and the others listed in
its docstring).

The `lossaudit` command runs `check` and `check-binary` from the terminal, as in the quickstart. Its status is 0
when the loss keeps the decision, 1 when it does not, and 2 when the loss could not be checked. `lossaudit scan`
ends with 0 when it finds no call with both, 1 when it finds one, and 2 when there was nothing it could read. A
call that is meant as it stands is left out when one of its lines carries the comment `# lossaudit: ignore`.
`scan_paths` returns the findings, the files it read and the files it could not parse; with `every=True`,
`lossaudit.scan.scan_file` and `scan_source` also return the calls with one of the two, or with neither. Without a
command,
`lossaudit` (or `python -m lossaudit`) prints a short tour, computed on the spot (saved in
`examples/output/tour.txt`). The type hints are checked with mypy and shipped with the package (`py.typed`).
`examples/`, `audit/`, `studies/`, `survey/` and `docs/` are not part of the installed package.

## Limits

* What a loss "asks for" is the minimiser of its expected value at one input. A trained network approaches it only
  as far as its capacity, its data and its training allow. The numbers under "The finding" are properties of the
  losses. The trained-model evidence here is one study with two small networks on two data sets and one synthetic
  demonstration. Nothing is shown about large or pretrained models.
* At moderate weight ratios the effect is small (2.4% and 1.6% of random label distributions at weights from 1 to
  10). It is severe at large ratios, which inverse-frequency weights reach on strongly imbalanced data, above all
  with two classes or with one logit per label.
* The share of changed decisions is over random label distributions, not over the inputs of a real task.
* How often the two options are set together is known for public code only, from one survey whose counts are
  lower bounds for the phrases it searched. It does not show how large the weights are, and nothing is known about
  code that is not public.
* At the minimiser the ranking of inputs is not affected, and in the study it changed little. So a threshold
  tuned per label on validation data should compensate for most of the one-logit case. That was not tested.
* The check is numerical. "Keeps the decision" is a statement about the sampled label distributions and the certain
  inputs, not a proof.
* The loss must be written in PyTorch (Keras 3 on its torch backend works) and be differentiable in the scores. A
  multi-class hinge loss is not: its best answer is often a tie between classes, and `check` does not judge it
  reliably.
* The label of an example is one class, also with `targets='one_hot'`. For a loss that is linear in its target
  rows, as cross-entropy on soft targets is, the answer also holds for training on mixed targets (mixup, cutmix),
  with the expected target in the place of the label probabilities. For other losses it does not.
* The audit checks each call at one setting of its options, in the library versions listed on its page.
* The scan finds the library calls in its table by the names of their arguments, and resolves a call through the
  imports of its file. It does not find a loss that a project writes itself, a copy of a library's loss inside a
  project, targets that are smoothed by hand before a weighted loss, options that are set in a configuration file
  or on a command line, or a loss that reaches its call through a variable or a registry. It does not follow a
  parameter of a function to the places where the function is called, so a weight that is such a parameter counts
  as a value. It reads no values, so it says nothing about the size of the effect.
* The cost grows with the number of classes. On one CPU core a check of PyTorch's weighted, smoothed cross-entropy
  took about 2 seconds at 10 classes, 18 seconds at 100 and 114 seconds at 1000 (`examples/many_classes.py`, output
  in `examples/output/many_classes.txt`; torch 2.15.0). Above 20 classes the check uses a first-order method from
  one start, which does not look for a second minimum of a loss that is not convex. Above 100 classes it draws
  fewer label distributions, 50 of them at 1000 classes, unless `n_samples` is given.
* With many classes a label distribution drawn at random is nearly flat: at 1000 classes the most probable class of
  the clearest overturned case has probability 0.007. The share of changed decisions then describes very uncertain
  inputs. For inputs that are certain of their class the effect shrinks as the classes grow: at 1000 classes such
  an input is decided as the heavy class only from a weight ratio of 9001.

## Background

Studying a loss through its minimiser is classical: proper scoring rules, classification calibration (Bartlett,
Jordan and McAuliffe, 2006; Tewari and Bartlett, 2007) and cost-sensitive decision thresholds (Elkan, 2001). Label
smoothing is from Szegedy et al. (2016), and logit adjustment for long-tailed data from Menon et al. (2021). This
package adds a check that runs on your own loss, the observation that one pattern recurs in seven libraries, an
audit of 116 loss calls, the fix as drop-in functions, a scan that finds the pattern in source code, and a count
of how often public code has it.

## Development

Everything, the tests included, runs on a CPU:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

The 90 tests take about two minutes on one core. Ten of them compare the table of the scan with the signatures of
a library other than PyTorch, and are skipped where that library is not installed. [CONTRIBUTING.md][contributing]
has the conventions, among them the two rules that keep the numbers honest: a number in this file comes from a
saved output, and the registered files of a study are never edited. [CHANGELOG.md][changelog] lists what changed in
each version.

## Citing

If you use lossaudit or its findings, please cite it. GitHub's "Cite this repository" button reads
[CITATION.cff][citation]; in BibTeX:

```bibtex
@software{hummelmose_lossaudit_2026,
  author  = {Hummelmose, Andreas Svanberg},
  title   = {lossaudit: what does your loss function ask for?},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Andreas-Hum/lossaudit}
}
```

## Licence

[MIT][licence].

<!-- Links to files of the repository are written out in full, and so are the pictures at the top: this file is
     also the page of the package on the Python package index, where a relative link leads nowhere. -->
[audit]: https://github.com/Andreas-Hum/lossaudit/blob/main/audit/README.md
[changelog]: https://github.com/Andreas-Hum/lossaudit/blob/main/CHANGELOG.md
[citation]: https://github.com/Andreas-Hum/lossaudit/blob/main/CITATION.cff
[contributing]: https://github.com/Andreas-Hum/lossaudit/blob/main/CONTRIBUTING.md
[licence]: https://github.com/Andreas-Hum/lossaudit/blob/main/LICENSE
[survey]: https://github.com/Andreas-Hum/lossaudit/blob/main/survey/README.md

# What common classification losses ask for

At every input a classification loss has a best possible answer: the one that makes the expected loss
smallest.  This page works that answer out for 116 calls of classification losses from 8 libraries,
and compares the decision it leads to with the decision the call is meant to make.

The page is written by [`audit.py`](audit.py), which gives every call to `lossaudit.check` and
`lossaudit.flip_ratio`, or to `lossaudit.check_binary`.  Nothing on it is typed by hand: to change it, change
the script and run it again.

Versions: lossaudit 0.2.0, torch 2.15.0+cpu, torchvision 0.29.2+cpu, keras 3.16.0, timm 1.0.32, monai 1.6.2, segmentation-models-pytorch 0.6.0, pytorch-toolbelt 0.8.0, mmpretrain 1.2.0.  The run took under 6 minutes on one CPU core.

## Summary

Of the 116 library calls, **86 keep the intended decision** and **30 change it**.

| Why the decision changes | Calls | Libraries |
|---|---|---|
| a weight multiplies labels that carry smoothing mass | 20 | PyTorch, torchvision, Keras, timm, MONAI, segmentation_models_pytorch, pytorch_toolbelt, mmpretrain |
| the weight multiplies the whole term of a class, for absent labels as well as for present ones | 2 | segmentation_models_pytorch, pytorch_toolbelt |
| one logit per class: the weights act on the odds of each class | 1 | timm |
| by design: the loss treats present and absent labels differently | 6 | timm, mmpretrain |
| by design: the loss moves the threshold of a rare label | 1 | timm |

**A weight multiplies labels that carry smoothing mass.**  This is the finding described in the [README](../README.md#the-finding).  With label smoothing, every class gets a little label mass at every input, and a class weight, a `pos_weight` or an `alpha` multiplies that mass as well, so the loss stops asking for the weighted decision.  The rows marked *the fix in this package* show the same settings with `lossaudit.fixes`.

**The weight multiplies the whole term of a class.**  In these focal losses the weight of a class multiplies what the class costs where it is the label and also what it costs where it is not.  It is therefore not the cost of missing that class, and the decision is not the weighted one.  The note of each row says how the decision compares with the most probable class.

**One logit per class.**  A `pos_weight` per class moves the threshold of each class on its own.  The class with the largest score is then the one with the largest `w[k] * p[k] / (1 - p[k])`, which is not always the one with the largest `w[k] * p[k]`.

**By design.**  Asymmetric and distribution-balanced losses move the threshold on purpose.  Their rows record where it ends up.

The 4 rows marked *the fix in this package* are not counted above.  All of them keep the decision.

## How to read the tables

**Several classes.**  `z` are the scores of a batch, `y` its class indices, `t` targets given as
probabilities and `w` class weights.  Each call is checked at 3 and at 10 classes, on random label
distributions (581 to 588 at 3 classes and 565 to 571 at 10 classes) and on the inputs that are certain of their class.  All smoothing is 0.1.

* *Intended decision*: the most probable class.  For a call that takes class weights it is the class with
  the largest `w[k] * p[k]`, which is what cross-entropy with class weights asks for.  The weights rise
  evenly on a log scale from 1 to 10.
* *Changed*: the share of the label distributions at which the loss asks for another class than intended.
* *Inputs certain of their class*: whether an input that is certainly one class is given that class.  For
  a call with class weights, the weights (1, ..., 1, r) are also tried, up to r = 10,000,000; the column
  gives the smallest r at which an input that is certainly a light class is given the heavy one.
* *Asks for the probabilities*: whether the best answer is the label distribution itself (with class
  weights: `w[k] * p[k]`, normalised), so that the outputs of the model can be read as probabilities.  A
  loss can keep the decision without that, as label smoothing does.  The distance allowed is 0.0001, and
  0.001 for a call that computes in single precision inside.
* *Verdict*: `keeps` when no decision changed at 3 or at 10 classes and every input that is certain of
  its class keeps it; `changes` otherwise.

**One logit.**  `z` is the logit of one label, `y` is 0 or 1, and `t` a target given as a probability.  The
answer of the loss is "present" where its best logit is positive.

* *Intended threshold*: the label probability above which the answer should be "present".  It is 1/2; or
  `1 / (1 + pos_weight)` for a call with a `pos_weight`; or `1 - alpha` for a call with an `alpha` that
  weights present labels `alpha` and absent labels `1 - alpha`.
* *Measured threshold*: the label probability at which the best logit of the loss turns positive.
* *Verdict*: `keeps` when the two agree to 0.002 and `shifted` when they do not; `always positive` when
  the best logit is positive even where the label is certainly absent.

## PyTorch

Installed: torch 2.15.0+cpu.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `F.cross_entropy(z, y)` | the most probable class | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `F.cross_entropy(z, y, label_smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `F.cross_entropy(z, y, weight=w)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `F.cross_entropy(z, y, weight=w, label_smoothing=0.1)` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |
| `F.cross_entropy(z, t, weight=w) on targets t smoothed uniformly` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |
| `lossaudit.fixes.cross_entropy(z, y, weight=w, label_smoothing=0.1)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps | the fix in this package |
| `F.nll_loss(F.log_softmax(z, 1), y, weight=w)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `F.kl_div(F.log_softmax(z, 1), t) on targets t smoothed uniformly` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `F.multi_margin_loss(z, y, p=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `F.binary_cross_entropy_with_logits(z, y)` | 0.5000 | 0.5000 | keeps |  |
| `F.binary_cross_entropy_with_logits(z, y, weight=3)` | 0.5000 | 0.5000 | keeps |  |
| `F.binary_cross_entropy_with_logits(z, y, pos_weight=5)` | 0.1667 | 0.1667 | keeps |  |
| `F.binary_cross_entropy_with_logits(z, y, pos_weight=20)` | 0.0476 | 0.0476 | keeps |  |
| `F.binary_cross_entropy_with_logits(z, t, pos_weight=5) on targets t smoothed towards 1/2` | 0.1667 | 0.1296 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `F.binary_cross_entropy_with_logits(z, t, pos_weight=20) on targets t smoothed towards 1/2` | 0.0476 | none: asks for probability 0.51 where the label is certainly absent | **always positive** | a weight multiplies labels that carry smoothing mass |
| `lossaudit.fixes.binary_cross_entropy_with_logits(z, y, pos_weight=5, label_smoothing=0.1)` | 0.1667 | 0.1667 | keeps | the fix in this package |
| `lossaudit.fixes.binary_cross_entropy_with_logits(z, y, pos_weight=20, label_smoothing=0.1)` | 0.0476 | 0.0476 | keeps | the fix in this package |
| `F.multilabel_soft_margin_loss(z, y, weight=3)` | 0.5000 | 0.5000 | keeps |  |
| `F.soft_margin_loss(z, 2 * y - 1)` | 0.5000 | 0.5000 | keeps |  |

## torchvision

Installed: torchvision 0.29.2+cpu.

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `sigmoid_focal_loss(z, y, alpha=-1, gamma=2)` | 0.5000 | 0.5000 | keeps |  |
| `sigmoid_focal_loss(z, y, alpha=0.25, gamma=2)` | 0.7500 | 0.7500 | keeps |  |
| `sigmoid_focal_loss(z, t, alpha=0.25, gamma=2) on targets t smoothed towards 1/2` | 0.7500 | 0.7250 | **shifted** | a weight multiplies labels that carry smoothing mass |

## Keras

Installed: keras 3.16.0.  Run on the torch backend.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `CategoricalCrossentropy(from_logits=True)` | the most probable class | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalCrossentropy(from_logits=True, label_smoothing=0.1) with class_weight=w in fit()` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps | `fit` multiplies the loss of each example by the weight of its label |
| `SparseCategoricalCrossentropy(from_logits=True)` | the most probable class | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `KLDivergence() on targets smoothed uniformly` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2, label_smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2, label_smoothing=0.1)` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |
| `CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2) on lossaudit.fixes.smooth_targets` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps | the fix in this package |
| `SparseCategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `SparseCategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CategoricalGeneralizedCrossEntropy(q=0.5)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |

All of these calls compute in single precision inside and were checked in single precision.

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `BinaryCrossentropy(from_logits=True)` | 0.5000 | 0.5000 | keeps |  |
| `BinaryCrossentropy(from_logits=True, label_smoothing=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `BinaryCrossentropy(from_logits=True, label_smoothing=0.1) with class_weight={0: 1, 1: 5} in fit()` | 0.1667 | 0.1667 | keeps | `fit` multiplies the loss of each example by the weight of its label |
| `BinaryCrossentropy(from_logits=True, label_smoothing=0.1) with class_weight={0: 1, 1: 20} in fit()` | 0.0476 | 0.0476 | keeps | `fit` multiplies the loss of each example by the weight of its label |
| `BinaryFocalCrossentropy(from_logits=True, gamma=2)` | 0.5000 | 0.5000 | keeps |  |
| `BinaryFocalCrossentropy(from_logits=True, gamma=2, label_smoothing=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `BinaryFocalCrossentropy(from_logits=True, gamma=2, apply_class_balancing=True, alpha=0.25)` | 0.7500 | 0.7500 | keeps |  |
| `BinaryFocalCrossentropy(from_logits=True, gamma=2, apply_class_balancing=True, alpha=0.25, label_smoothing=0.1)` | 0.7500 | 0.7250 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `Hinge()` | 0.5000 | 0.5000 | keeps |  |
| `SquaredHinge()` | 0.5000 | 0.5000 | keeps |  |

## timm

Installed: timm 1.0.32.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `LabelSmoothingCrossEntropy(0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `SoftTargetCrossEntropy() on targets smoothed uniformly` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `PolyCrossEntropy(epsilon=2, smoothing=0)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `PolyCrossEntropy(epsilon=2, smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `PolyCrossEntropy(epsilon=-1, smoothing=0)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `PolyCrossEntropy(epsilon=-1, smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps=0)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `BinaryCrossEntropy(smoothing=0.1) on class indices` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `BinaryCrossEntropy(smoothing=0.1, pos_weight=20) on class indices` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `BinaryCrossEntropy(smoothing=0, pos_weight=w) on class indices` | the largest `w[k] * p[k]` | 11.2% | 6.3% | keep their class | no | **changes** | one logit per class: the weights act on the odds of each class |
| `BinaryCrossEntropy(smoothing=0.1, pos_weight=w) on class indices` | the largest `w[k] * p[k]` | 8.5% | 4.4% | flip once the weight ratio passes 406 (3 classes) and 1001 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |

Checked in single precision, because the call computes in single precision inside: `PolyCrossEntropy(epsilon=2, smoothing=0)`, `PolyCrossEntropy(epsilon=2, smoothing=0.1)`, `PolyCrossEntropy(epsilon=-1, smoothing=0)`, `PolyCrossEntropy(epsilon=-1, smoothing=0.1)`.

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `create_classification_loss('bce', multi_label=True)` | 0.5000 | 0.5000 | keeps |  |
| `create_classification_loss('bce', multi_label=True, smoothing=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `create_classification_loss('bce', multi_label=True, class_weight=3)` | 0.5000 | 0.5000 | keeps |  |
| `create_classification_loss('bce', multi_label=True, pos_weight=5)` | 0.1667 | 0.1667 | keeps |  |
| `create_classification_loss('bce', multi_label=True, pos_weight=20)` | 0.0476 | 0.0476 | keeps |  |
| `create_classification_loss('bce', multi_label=True, smoothing=0.1, pos_weight=5)` | 0.1667 | 0.1296 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `create_classification_loss('bce', multi_label=True, smoothing=0.1, pos_weight=20)` | 0.0476 | none: asks for probability 0.51 where the label is certainly absent | **always positive** | a weight multiplies labels that carry smoothing mass |
| `create_classification_loss('asl', multi_label=True)` | 0.5000 | 0.1473 | **shifted** | by design: the loss treats present and absent labels differently |
| `create_classification_loss('asl', multi_label=True, asl_clip=0)` | 0.5000 | 0.2178 | **shifted** | by design: the loss treats present and absent labels differently |
| `create_classification_loss('asl', multi_label=True, smoothing=0.1)` | 0.5000 | 0.1687 | **shifted** | by design: the loss treats present and absent labels differently |
| `create_classification_loss('asl', multi_label=True, pos_weight=5)` | 0.1667 | 0.0334 | **shifted** | by design: the loss treats present and absent labels differently |
| `create_classification_loss('poly', multi_label=True)` | 0.5000 | 0.5000 | keeps |  |
| `create_classification_loss('poly', multi_label=True, smoothing=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `create_classification_loss('poly', multi_label=True, poly_gamma=2, poly_alpha=0.25)` | 0.7500 | 0.7500 | keeps |  |
| `create_classification_loss('poly', multi_label=True, poly_gamma=2, poly_alpha=0.25, smoothing=0.1)` | 0.7500 | 0.7250 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `create_classification_loss('db', multi_label=True, class_counts=[500], num_samples=1000)` | 0.5000 | 0.5008 | keeps | one label alone; the loss also weights examples by the labels that occur together |
| `create_classification_loss('db', multi_label=True, class_counts=[50], num_samples=1000)` | 0.5000 | 0.4258 | **shifted** | one label alone; the loss also weights examples by the labels that occur together; by design: the loss moves the threshold of a rare label |

## MONAI

Installed: monai 1.6.2.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, weight=w)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps |  |
| `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, alpha=0.75)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | no | keeps | alpha weights the first class 1 - alpha and every other class alpha |
| `DiceCELoss(softmax=True, weight=w), its cross-entropy part` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `DiceCELoss(softmax=True, weight=w, label_smoothing=0.1), its cross-entropy part` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |

Checked in single precision, because the call computes in single precision inside: `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2)`, `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, weight=w)`, `FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, alpha=0.75)`.

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `FocalLoss(use_softmax=False, gamma=2)` | 0.5000 | 0.5000 | keeps |  |
| `FocalLoss(use_softmax=False, gamma=2, alpha=0.25)` | 0.7500 | 0.7500 | keeps |  |

## segmentation_models_pytorch

Installed: segmentation-models-pytorch 0.6.0.  Only the loss modules were loaded, from the files of the installed package.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `SoftCrossEntropyLoss(smooth_factor=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `FocalLoss('multiclass', gamma=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps | one logit per class |
| `FocalLoss('multiclass', gamma=2, class_weights=w)` | the largest `w[k] * p[k]` | 44.4% | 59.4% | keep their class | no | **changes** | the weight multiplies the whole term of a class, for absent labels as well as for present ones; the decision stays the most probable class, as without the weights |

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `SoftBCEWithLogitsLoss()` | 0.5000 | 0.5000 | keeps |  |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `SoftBCEWithLogitsLoss(pos_weight=5)` | 0.1667 | 0.1667 | keeps |  |
| `SoftBCEWithLogitsLoss(pos_weight=20)` | 0.0476 | 0.0476 | keeps |  |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=5)` | 0.1667 | 0.0833 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=20)` | 0.0476 | none: asks for probability 0.69 where the label is certainly absent | **always positive** | a weight multiplies labels that carry smoothing mass |
| `FocalLoss('binary', gamma=2)` | 0.5000 | 0.5000 | keeps |  |
| `FocalLoss('binary', alpha=0.25, gamma=2)` | 0.7500 | 0.7500 | keeps |  |

## pytorch_toolbelt

Installed: pytorch-toolbelt 0.8.0.  Only the loss modules were loaded, from the files of the installed package.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `SoftCrossEntropyLoss(smooth_factor=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CrossEntropyFocalLoss(gamma=2)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `CrossEntropyFocalLoss(gamma=2, class_weights=w)` | the largest `w[k] * p[k]` | 81.5% | 98.4% | keep their class | no | **changes** | the weight multiplies the whole term of a class, for absent labels as well as for present ones; against the most probable class the decision changes at 50.1% (3 classes) and 83.0% (10 classes) of the label distributions; 6 of the 3-class label distributions have two best answers |
| `BiTemperedLogisticLoss(t1=0.8, t2=1.2, smoothing=0)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `BiTemperedLogisticLoss(t1=0.8, t2=1.2, smoothing=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `SoftBCEWithLogitsLoss()` | 0.5000 | 0.5000 | keeps |  |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1)` | 0.5000 | 0.5000 | keeps |  |
| `SoftBCEWithLogitsLoss(pos_weight=5)` | 0.1667 | 0.1667 | keeps |  |
| `SoftBCEWithLogitsLoss(pos_weight=20)` | 0.0476 | 0.0476 | keeps |  |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=5)` | 0.1667 | 0.0833 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=20)` | 0.0476 | none: asks for probability 0.69 where the label is certainly absent | **always positive** | a weight multiplies labels that carry smoothing mass |
| `BinaryFocalLoss(gamma=2)` | 0.5000 | 0.5000 | keeps |  |
| `BinaryFocalLoss(alpha=0.25, gamma=2)` | 0.7500 | 0.7500 | keeps |  |

## mmpretrain

Installed: mmpretrain 1.2.0.  Only the loss modules were loaded, from the files of the installed package.

**Several classes**

| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class | Asks for the probabilities | Verdict | Note |
|---|---|---|---|---|---|---|---|
| `CrossEntropyLoss()` | the most probable class | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `CrossEntropyLoss(class_weight=w)` | the largest `w[k] * p[k]` | 0.0% | 0.0% | keep their class | yes | keeps |  |
| `CrossEntropyLoss(use_soft=True, class_weight=w) on targets smoothed uniformly` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |
| `LabelSmoothLoss(label_smooth_val=0.1)` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `LabelSmoothLoss(label_smooth_val=0.1, mode='classy_vision')` | the most probable class | 0.0% | 0.0% | keep their class | no | keeps |  |
| `LabelSmoothLoss(label_smooth_val=0.1, class_weight=w)` | the largest `w[k] * p[k]` | 2.4% | 1.6% | flip once the weight ratio passes 28 (3 classes) and 91 (10 classes) | no | **changes** | a weight multiplies labels that carry smoothing mass |

**One logit**

| Call | Intended threshold | Measured threshold | Verdict | Note |
|---|---|---|---|---|
| `CrossEntropyLoss(use_sigmoid=True)` | 0.5000 | 0.5000 | keeps |  |
| `CrossEntropyLoss(use_sigmoid=True, pos_weight=5)` | 0.1667 | 0.1667 | keeps |  |
| `CrossEntropyLoss(use_sigmoid=True, pos_weight=20)` | 0.0476 | 0.0476 | keeps |  |
| `LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label')` | 0.5000 | 0.5000 | keeps |  |
| `LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label', pos_weight=5)` | 0.1667 | 0.0833 | **shifted** | a weight multiplies labels that carry smoothing mass |
| `LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label', pos_weight=20)` | 0.0476 | none: asks for probability 0.69 where the label is certainly absent | **always positive** | a weight multiplies labels that carry smoothing mass |
| `FocalLoss(gamma=2, alpha=0.25)` | 0.7500 | 0.7500 | keeps |  |
| `AsymmetricLoss()` | 0.5000 | 0.1276 | **shifted** | by design: the loss treats present and absent labels differently |
| `AsymmetricLoss(clip=0)` | 0.5000 | 0.1908 | **shifted** | by design: the loss treats present and absent labels differently |

## Not covered

* **Losses that are not a sum over examples.**  Dice, Tversky, Jaccard, Lovász and other overlap losses score a
  whole image or batch at once, so the best answer for one example depends on the others.  That includes the Dice
  part of MONAI's `DiceCELoss`; only its cross-entropy part is in the table.  The same holds for losses that set
  their weights from the batch (`BalancedBCEWithLogitsLoss` in pytorch_toolbelt) or from counts gathered during
  training (`SeesawLoss` in mmpretrain).
* **Multi-class hinge losses** (`F.multi_margin_loss` with `p=1`, Keras `CategoricalHinge`).  They are not
  differentiable, and their best answer is often a tie between classes, which the search of the check does not
  resolve.  The squared hinge (`p=2`) and the hinge losses on one logit are in the tables.
* **Multi-label losses that tie the labels of an example together** (timm `TwoWayLoss` and `ZlprLoss`, PyTorch
  `MultiLabelMarginLoss`), losses that need several views of an input (timm `JsdCrossEntropy`), and ranking,
  embedding and regression losses.
* **Other settings.**  Each call is checked with the options shown: smoothing 0.1, focusing 2, and the weights
  described above.  Another setting of the same loss can behave differently; `lossaudit.check` takes a few
  seconds to say.
* **Trained networks.**  Every row is the best possible answer at one input.  What a network of limited size
  reaches after a limited number of steps is a separate question; the
  [study](../studies/multilabel_real_data/README.md) in this repository measures it for one of the rows.

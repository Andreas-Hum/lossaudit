# Class weights with label smoothing on two real multi-label data sets

**Question.** The main README shows what the loss asks for when `pos_weight` and label smoothing are used
together with one logit per label: the answer "present" at every input, once `pos_weight` reaches `2/ε − 1`
(19 at smoothing 0.1). Do networks trained on real data do that, and does the fix remove it?

**Answer.** Yes on both data sets, in every seed. With `pos_weight` = negatives / positives and smoothing 0.1
towards 1/2 (the call that timm's multi-label loss builds), every label with `pos_weight` of at least 30 was
predicted "present" on at least 99.1% of the test inputs of GoEmotions and at least 99.9% of those of ChestMNIST,
and the balanced accuracy of those labels was 0.50. With weights alone it was 0.75 and 0.71. Smoothing towards
`1/(1 + pos_weight)` instead gave nearly the decisions of weights alone: the share predicted "present", averaged
over those labels, differed by at most 0.021. Five predictions with numeric bounds were fixed before the test splits were evaluated; all five
held in every seed on both data sets (96 of 96 parts). The limits are in section 6.

40 runs of two small networks on one CPU core each; nothing here is about large or pretrained models.

## 1. The statement under test

One label, one logit `z`, `q = sigmoid(z)`. For an input with label `t` (0 or 1), positive weight `r` and smoothing
`ε` towards a centre `c`, the loss is

```
−[ r · t′ · log q + (1 − t′) · log(1 − q) ],        t′ = (1 − ε) · t + ε · c.
```

At an input where the label is present with probability `η`, the expected loss is smallest at

```
q* = r·s / (r·s + 1 − s),        s = (1 − ε) · η + ε · c,
```

and `q* > 1/2` exactly when `η > (1/(1 + r) − ε·c) / (1 − ε)`.

*Proof.* The expected loss is `−[r·s·log q + (1 − s)·log(1 − q)]`. It is convex in `z`, and its derivative in `z`
is `(r·s + 1 − s)·q − r·s`. So the minimiser is `q* = r·s/(r·s + 1 − s)`, and `q* > 1/2` exactly when
`r·s > 1 − s`, that is `s > 1/(1 + r)`. ∎

Four cases follow.

* **The libraries' combination, `c = 1/2`.** The threshold on `η` is `(1/(1 + r) − ε/2)/(1 − ε)` instead of
  `1/(1 + r)`. It is zero or negative, so that the best answer is "present" at every input, exactly when
  `r ≥ (2 − ε)/ε`: 19 at `ε = 0.1`, 99 at `ε = 0.02`. With `r` = negatives / positives this is every label whose
  share of positives is at most `ε/2`.
* **The fix, `c = 1/(1 + r)`.** The threshold is `1/(1 + r)` for every `ε`.
* **The parts.** Weights alone (`ε = 0`): threshold `1/(1 + r)`, which is the label's base rate when
  `r` = negatives / positives. Smoothing alone (`r = 1`, `c = 1/2`): threshold 1/2.
* **Ranking.** `q*` increases with `η` in every case, so at the minimiser all four losses order the inputs alike.

A multi-label loss is a sum over labels with one logit each, so the statement applies to each label separately.
The statement is exact. What the study tests is the step from the loss to a trained network: that the output of
a trained network at an input is close enough to `q*` for its decision to be the one the loss asks for.

## 2. Design

**Data.** Nothing is downloaded by the code and no data is in this repository; `data.py` checks the files by
SHA-256.

| | GoEmotions | ChestMNIST |
|---|---|---|
| What | Reddit comments, 28 emotion labels (Demszky et al., 2020) | chest X-rays at 28 × 28 pixels, 14 findings (MedMNIST v2, Yang et al., 2023; images from NIH ChestX-ray14, Wang et al., 2017) |
| Train, validation, test | 43,410, 5,426, 5,427 | 78,468, 11,219, 22,433 |
| Labels rarer than 5% in the training split | 21 of 28 | 9 of 14 |

**Label groups**, from the training counts alone, with `r` = negatives / positives of each label.

| Group | Rule at smoothing 0.1 | Meaning | GoEmotions | ChestMNIST |
|---|---|---|---|---|
| H | `r ≥ 30` | beyond the critical ratio 19 by a factor of at least 30/19 | 16 labels | 7 labels |
| M | between | too close to the critical ratio for a prediction | 10 labels | 4 labels |
| L | `r ≤ 12.03` | below the critical ratio by the same factor | 2 labels | 3 labels |

At smoothing 0.02 the critical ratio is 99, and the same rule gives H₂: `r ≥ 156.3` (4 labels and 1 label) and
X: the H labels with `r ≤ 62.7` (8 labels and 4 labels), which the statement calls lost at 0.1 and kept at 0.02.

**Models**, trained from random initialisation on one CPU thread with Adam, learning rate 0.001 with cosine decay,
batch 128, no weight decay. The model after the last epoch is evaluated; nothing is selected on any split.

* GoEmotions: the mean of 128-dimensional embeddings of words and neighbouring word pairs (44,393 entries, built
  from the training split), dropout 0.3, one hidden layer of 256 units; 12 epochs.
* ChestMNIST: four 3 × 3 convolutions (32, 64, 128, 256 channels) with batch normalisation, global average
  pooling, one linear layer; no augmentation; 8 epochs.

**Losses** (`train.py`), all with `r` = negatives / positives per label:

| Arm | Loss |
|---|---|
| A | `torch.nn.BCEWithLogitsLoss(pos_weight=r)`: weights alone |
| B | `timm.loss.create_classification_loss('bce', multi_label=True, smoothing=0.1, pos_weight=r)`: the libraries' combination |
| B2 | as B with smoothing 0.02 |
| C | `pos_weight=r` on targets smoothed by 0.1 towards `1/(1 + r)`: the fix, equal to `lossaudit.fixes.BCEWithLogitsLoss(pos_weight=r, label_smoothing=0.1)` |
| D | `torch.nn.BCEWithLogitsLoss()` on targets smoothed by 0.1 towards 1/2: smoothing alone |

`train.py` asserts on random numbers that timm's call equals `pos_weight` on targets smoothed towards 1/2, and
`check_fix.py` checks that arm C is the function in this package (output in `check_fix.txt`).

**Quantities**, per run and label, on the evaluated split, at the decision threshold 0.5 (logit above zero):

* PPR, the share of inputs predicted "present";
* BA, the balanced accuracy (the mean of the true-positive and true-negative rates);
* AUC, the area under the ROC curve.

BA and AUC are computed only for labels with at least 20 positives in the evaluated split. A group value such as
PPR_H is the plain mean over the labels of the group.

## 3. How the bounds were fixed

1. **Before any model was trained on either data set**, the statement, the whole design above, the forms of five
   predictions, three stop rules and the rule that turns pilot values into numeric bounds were written down
   (`registration/pilot_rule.md`).
2. **Pilot.** 20 runs (seeds 100 and 101, five arms, two data sets), evaluated on the validation split only. The
   stop rules asked that the pipeline works (mean AUC of arm A at least 0.75 and 0.65), that the flaw shows
   (H labels predicted present on at least 0.90 of the inputs on average under arm B, none below 0.75), and that
   the fix works (PPR_H of arm C within 0.20 of arm A). All three held. Had the second or third failed, the
   study would have stopped there and been reported as it was.
3. **Bounds.** Each bound is the less favourable of the two pilot values, moved further by a margin of three
   times the gap between the two pilot seeds and at least 0.05 for PPR and BA and 0.01 for AUC, and rounded away
   from the pilot values to two decimals. Two limits were fixed whatever the pilot showed: the bounds on PPR in
   P1 and P5 not below 0.75, and the bound on BA in P1 not above 0.55. The bounds were written down with the
   pilot's numbers
   (`registration/prereg.md`, `prereg.json`), and the files were hashed (`registration/hashes.txt`), before the
   first registered run.
4. **Registered runs.** 40 runs with other seeds (0 to 4 on GoEmotions, 0 to 2 on ChestMNIST), evaluated on the
   test split, on which no pilot model had been evaluated. `score.py` scored them once; it refuses to run when a
   score file exists.

This is a self-imposed protocol. The commits that fix this order are in a research repository that is not
public, so the order cannot be checked from here. What can be checked here is that the code, the bounds and the
40 result files give every number below (`python3 report.py`), and that the pilot's result files give the
bounds (`python3 score.py pilot`).

## 4. Result

**All five predictions hold, each in every seed on both data sets: 96 of 96 parts** (P1 16 of 16, P2 24 of 24,
P3 16 of 16, P4 16 of 16, P5 24 of 24). No run failed, was repeated or was left out (`runs/run_all.log`).

**GoEmotions**, test split, seeds 0 to 4

| Prediction | Part | Bound | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|---|---|
| P1, lost under the libraries' combination | smallest PPR of an H label under B, at least | 0.94 | 0.9943 | 0.9923 | 0.9934 | 0.9919 | 0.9934 |
| P1 | BA_H under B, at most | 0.55 | 0.5007 | 0.5008 | 0.5007 | 0.5008 | 0.5008 |
| P2, neither part alone does it | PPR_H under A, at most | 0.20 | 0.1480 | 0.1493 | 0.1465 | 0.1488 | 0.1509 |
| P2 | PPR_H under D, at most | 0.06 | 0.0003 | 0.0003 | 0.0002 | 0.0003 | 0.0003 |
| P2 | BA_H under A, at least | 0.70 | 0.7528 | 0.7457 | 0.7532 | 0.7555 | 0.7604 |
| P3, the fix | absolute difference of PPR_H between C and A, at most | 0.07 | 0.0200 | 0.0195 | 0.0202 | 0.0190 | 0.0195 |
| P3 | BA_H under C minus BA_H under A, at least | −0.05 | 0.0056 | 0.0027 | 0.0053 | 0.0084 | 0.0059 |
| P4, ranking does not show it | absolute difference of AUC_H between B and A, at most | 0.04 | 0.0258 | 0.0276 | 0.0247 | 0.0274 | 0.0278 |
| P4 | absolute difference of AUC_H between C and A, at most | 0.04 | 0.0003 | 0.0001 | 0.0003 | 0.0001 | 0.0004 |
| P5, the critical ratio moves with ε | smallest PPR of an H₂ label under B2, at least | 0.94 | 1.0000 | 0.9996 | 0.9996 | 0.9994 | 0.9996 |
| P5 | PPR_X under B minus PPR_X under B2, at least | 0.53 | 0.5845 | 0.5838 | 0.5830 | 0.5766 | 0.5813 |
| P5 | BA_X under B2, at least | 0.67 | 0.7320 | 0.7281 | 0.7255 | 0.7332 | 0.7255 |

**ChestMNIST**, test split, seeds 0 to 2

| Prediction | Part | Bound | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| P1 | smallest PPR of an H label under B, at least | 0.94 | 1.0000 | 0.9999 | 0.9997 |
| P1 | BA_H under B, at most | 0.55 | 0.5000 | 0.5000 | 0.4999 |
| P2 | PPR_H under A, at most | 0.30 | 0.2566 | 0.2228 | 0.2295 |
| P2 | PPR_H under D, at most | 0.06 | 0.0004 | 0.0004 | 0.0003 |
| P2 | BA_H under A, at least | 0.65 | 0.7099 | 0.7091 | 0.7100 |
| P3 | absolute difference of PPR_H between C and A, at most | 0.06 | 0.0010 | 0.0048 | 0.0026 |
| P3 | BA_H under C minus BA_H under A, at least | −0.05 | −0.0003 | 0.0043 | 0.0009 |
| P4 | absolute difference of AUC_H between B and A, at most | 0.04 | 0.0180 | 0.0194 | 0.0174 |
| P4 | absolute difference of AUC_H between C and A, at most | 0.04 | 0.0000 | 0.0027 | 0.0028 |
| P5 | smallest PPR of an H₂ label under B2, at least | 0.95 | 1.0000 | 1.0000 | 1.0000 |
| P5 | PPR_X under B minus PPR_X under B2, at least | 0.59 | 0.6152 | 0.6474 | 0.6651 |
| P5 | BA_X under B2, at least | 0.69 | 0.7336 | 0.7352 | 0.7443 |

**By group of labels**, mean over seeds. Only the H group enters the predictions; M and L are reported.

| Data | Group | Quantity | A: weights | B: weights, smoothing 0.1 | B2: weights, smoothing 0.02 | C: the fix | D: smoothing |
|---|---|---|---|---|---|---|---|
| GoEmotions | H | PPR | 0.149 | 0.999 | 0.614 | 0.168 | 0.000 |
| GoEmotions | H | BA | 0.754 | 0.501 | 0.694 | 0.759 | 0.506 |
| GoEmotions | H | AUC | 0.841 | 0.814 | 0.838 | 0.841 | 0.777 |
| GoEmotions | M | PPR | 0.211 | 0.851 | 0.282 | 0.226 | 0.012 |
| GoEmotions | M | BA | 0.797 | 0.575 | 0.802 | 0.800 | 0.596 |
| GoEmotions | M | AUC | 0.864 | 0.862 | 0.872 | 0.865 | 0.852 |
| GoEmotions | L | PPR | 0.358 | 0.494 | 0.370 | 0.361 | 0.125 |
| GoEmotions | L | BA | 0.707 | 0.706 | 0.728 | 0.710 | 0.645 |
| GoEmotions | L | AUC | 0.778 | 0.806 | 0.801 | 0.780 | 0.832 |
| ChestMNIST | H | PPR | 0.236 | 1.000 | 0.545 | 0.238 | 0.000 |
| ChestMNIST | H | BA | 0.710 | 0.500 | 0.667 | 0.711 | 0.504 |
| ChestMNIST | H | AUC | 0.793 | 0.775 | 0.790 | 0.791 | 0.760 |
| ChestMNIST | M | PPR | 0.332 | 0.916 | 0.379 | 0.332 | 0.001 |
| ChestMNIST | M | BA | 0.677 | 0.535 | 0.677 | 0.678 | 0.503 |
| ChestMNIST | M | AUC | 0.734 | 0.730 | 0.735 | 0.734 | 0.726 |
| ChestMNIST | L | PPR | 0.378 | 0.524 | 0.388 | 0.379 | 0.029 |
| ChestMNIST | L | BA | 0.686 | 0.678 | 0.691 | 0.687 | 0.548 |
| ChestMNIST | L | AUC | 0.748 | 0.757 | 0.755 | 0.750 | 0.757 |

**Over all labels with at least 20 test positives**, mean over seeds (range over seeds in `report.txt`).

| Data | Quantity | A | B | B2 | C | D |
|---|---|---|---|---|---|---|
| GoEmotions | mean AUC | 0.845 | 0.833 | 0.849 | 0.846 | 0.811 |
| GoEmotions | mean F1 at the threshold 0.5 | 0.251 | 0.100 | 0.199 | 0.239 | 0.151 |
| ChestMNIST | mean AUC | 0.766 | 0.758 | 0.767 | 0.766 | 0.750 |
| ChestMNIST | mean F1 at the threshold 0.5 | 0.176 | 0.120 | 0.163 | 0.175 | 0.048 |

The tables for every single label are in `report.txt`.

## 5. What the tables show beyond the predictions

These observations were not predictions with bounds. They are reported because they qualify the result.

* **The damage is not confined to the labels beyond the critical ratio.** In the M group the libraries'
  combination predicts "present" on 85% (GoEmotions) and 92% (ChestMNIST) of the inputs, against 21% and 33% with
  weights alone, and balanced accuracy falls from 0.797 to 0.575 and from 0.677 to 0.535. The statement gives
  this below the critical ratio as well: at `r` = 13.8 the threshold on the label's probability falls from 0.068
  to 0.020.
* **Ranking is affected a little, in one direction.** At the minimiser the losses order the inputs alike. In
  the trained networks, AUC on the H labels under the libraries' combination was lower than with weights alone
  in every seed: by 0.025 to 0.028 on GoEmotions and by 0.017 to 0.019 on ChestMNIST (the bound was 0.04). Under
  the fix the difference is at most 0.003.
* **The fix is not free in every metric.** On GoEmotions its mean F1 at the threshold 0.5 is 0.012 below
  weights alone (0.239 against 0.251), while its balanced accuracy is not lower. On ChestMNIST the two are
  0.175 and 0.176.
* **Between the two critical ratios at smoothing 0.02.** `embarrassment` (`r` = 142.3, above 99 and below 156.3,
  so in no group with a prediction) is predicted "present" on 96% of the inputs.

## 6. Limits

* Two small networks trained from random initialisation, two data sets, one optimiser and one schedule, the
  model after the last epoch, decisions at the threshold 0.5. Nothing is shown about large or pretrained models,
  other optimisers, early stopping or other thresholds.
* A threshold tuned per label on validation data would undo most of the shift in principle, since the ranking is
  nearly the same. That was not tested. The study is about the decision that the loss itself asks for, which is
  what a default threshold uses.
* Only decisions were predicted. How far the logits sit from zero was not: an earlier test of the softmax case
  predicted the size of that margin and missed its bound on one of 36 numbers, so its verdict was "not
  supported". That verdict stands, and the size of the margin is neither computed nor claimed here.
* The bounds come from two pilot seeds on the validation split of the same two data sets. They say what
  "holds" meant in advance; they are not error bars.
* On GoEmotions three H labels (`grief`, `pride`, `relief`) have fewer than 20 test positives and enter the
  share predicted "present" only.
* The order of the protocol cannot be verified from this repository (section 3).

## 7. Reproduce

Used here: Python 3.13.18, torch 2.15.0 (CPU), timm 1.0.32, numpy 2.5.3, scipy 1.18.1.

```
pip install numpy scipy timm         # besides torch; check_fix.py also uses this package from ../../src
```

Data, into a folder `DATA` of your choice:

* `DATA/goemotions/`: `train.tsv`, `dev.tsv`, `test.tsv` and `emotions.txt` from the folder `goemotions/data` of
  the `google-research/google-research` repository on GitHub;
* `DATA/chest/chestmnist.npz` from Zenodo record 10519652 (MedMNIST v2).

```
python3 data.py DATA          # checks the five data files by SHA-256 and prints the label table
python3 score.py pilot        # the pilot's quantities, the stop rules and the bounds that the rule gives
python3 report.py             # every table of this page, from runs/
python3 check_fix.py          # arm C is lossaudit.fixes; arm B is timm's call
```

To train again: `run_all.py` skips a run whose result file exists, so move `runs/` aside first. Then

```
python3 run_all.py DATA registered     # 40 runs, four at a time; 5.67 hours of one CPU thread in total
python3 score.py registered            # scores once and writes runs/score.json
```

One run (GoEmotions, arm B, seed 0) was repeated on the same machine after the scoring and gave the same result
file, number for number, apart from the time taken. The other 39 were not repeated, and nothing is claimed about
other machines or library versions.

## 8. Files

| File | What it is |
|---|---|
| `data.py`, `train.py`, `run_all.py`, `score.py`, `prereg.json` | the code and the bounds, unchanged since they were hashed; `hashes.txt` holds their SHA-256, and `run_all.py` and `score.py` check it before a registered run or scoring |
| `registration/pilot_rule.md` | the rule, written before the pilot |
| `registration/prereg.md` | the pilot's values and the bounds, written before the registered runs |
| `registration/hashes.txt` | the hashes as registered: the seven files above and the study's theory note |
| `pilot/` | the 20 result files of the pilot (validation split) |
| `runs/` | the 40 result files of the registered runs (test split, per-label counts), `run_all.log`, `score.json` |
| `report.py`, `report.txt` | prints the tables from `runs/`; written after the scoring, scores nothing |
| `check_fix.py`, `check_fix.txt` | checks the losses of the arms against this package and timm; written after the scoring |

The two files in `registration/` are unchanged copies. They carry the study's number in the author's research
log (L-218) and refer to its theory note as `README.md`; that note is not in this repository, and sections 1
and 2 of this page restate its statement, proof and design. "L-204" there is the earlier test named in section 6.

## References

* D. Demszky, D. Movshovitz-Attias, J. Ko, A. Cowen, G. Nemade and S. Ravi. GoEmotions: a dataset of fine-grained
  emotions. ACL 2020.
* J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister and B. Ni. MedMNIST v2: a large-scale lightweight
  benchmark for 2D and 3D biomedical image classification. Scientific Data, 2023.
* X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri and R. M. Summers. ChestX-ray8: hospital-scale chest X-ray database
  and benchmarks on weakly-supervised classification and localization of common thorax diseases. CVPR 2017.

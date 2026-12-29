# L-218: pilot rule

Written and committed on 29 Dec 2026 before any model was trained on either data set. Before this file, the only
runs were two timing runs of one epoch on random numbers of the data's shape (`train.py --speed`: inputs and
labels replaced by noise, nothing evaluated): 16 seconds per epoch for GoEmotions, 95 for ChestMNIST.

## What the pilot is

- Seeds 100 and 101, all five arms, both data sets: 20 runs (`run_all.py DATA pilot`).
- Evaluated on the **validation split only**. The test split is not read by any pilot run. The registered runs
  use other seeds and the test split.
- Everything in `README.md` section 3 is fixed now: data, label groups, models, epochs, optimiser, arms,
  quantities.

## Stop rules

- **S1, the pipeline works.** Arm A's mean area under the ROC curve over all labels with at least 20 validation
  positives is at least 0.75 on GoEmotions and 0.65 on ChestMNIST, in both seeds. If not, the number of epochs
  is doubled once for that data set and its ten runs are repeated; if S1 fails again, the test is not registered.
- **S2, the flaw shows.** Under arm B, in both seeds and on both data sets: the H labels are predicted present
  on at least 0.90 of the validation inputs on average, and no H label on fewer than 0.75.
- **S3, the fix works.** In both seeds and on both data sets: the average share predicted present over the
  H labels under arm C differs from that under arm A by at most 0.20.

If S2 or S3 fails, the test is **not registered** and the line is stopped: no second design, no changed band,
no other data set in its place. The result is then reported as it is.

## Forms of the predictions (fixed now; the numbers come from the pilot)

PPR is the share of inputs predicted present, BA the balanced accuracy, AUC the area under the ROC curve; a
subscript H is the mean over the H labels (for BA and AUC: those with at least 20 positives in the evaluated
split). X is the set of labels that are H at ε = 0.1 and L at ε = 0.02 (30 ≤ r ≤ 62.7), and H₂ the set of labels
that are H at ε = 0.02 (r ≥ 156.3).

- **P1, lost under the libraries' combination.** Arm B: every H label has PPR ≥ p₁, and BA_H ≤ 0.5 + b₁.
- **P2, neither part alone does it.** PPR_H(A) ≤ a₂, PPR_H(D) ≤ d₂, and BA_H(A) ≥ 0.5 + b₂.
- **P3, the fix.** |PPR_H(C) − PPR_H(A)| ≤ c₃ and BA_H(C) ≥ BA_H(A) − b₃.
- **P4, ranking does not show it.** |AUC_H(B) − AUC_H(A)| ≤ u₄ and |AUC_H(C) − AUC_H(A)| ≤ u₄.
- **P5, the critical ratio moves with ε as the law says.** Arm B2: every H₂ label has PPR ≥ p₅;
  PPR_X(B2) ≤ PPR_X(B) − g₅; and BA_X(B2) ≥ 0.5 + b₅.

Each must hold in every registered seed, on each data set. Verdict: SUPPORTED if all five hold on both data
sets, otherwise NOT SUPPORTED with the count.

## How the numbers are set

For a bound "Q ≥ t": t is the smaller of the two pilot values minus a margin. For "Q ≤ t": the larger pilot
value plus a margin. For "|difference| ≤ t": the larger absolute pilot difference plus a margin. The margin is
three times the gap between the two pilot seeds, and at least 0.05 for PPR and BA and 0.01 for AUC. Bounds are
set per data set and rounded away from the pilot values to two decimals. Limits that the law itself gives are
kept whatever the pilot shows: p₁ and p₅ are not set below 0.75, and b₁ is not set above 0.05.

A part of P4 or P5 for which the rule cannot give a meaningful bound on a data set (for P5: a pilot value of
PPR_X(B) − PPR_X(B2) below 0.10, or of BA_X(B2) below 0.55) is left out of the registration for that data set and
listed in `prereg.md` as not registered, with the pilot values. P1, P2 and P3 are registered in full or not at
all.

## Not scored, reported

Per-label tables for all labels, the M and L groups, and F1 at the threshold 0.5. The margin in nats is not
computed (see `README.md` section 2).

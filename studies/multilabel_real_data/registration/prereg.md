# L-218: registration

29 Dec 2026. Written after the pilot and before any registered run. The claim, the design and the forms of the
predictions are in `README.md` and `pilot_rule.md`, which were committed before the pilot; nothing in them was
changed. This file adds the pilot's outcome and the numbers that the rule of `pilot_rule.md` gives.

## Pilot

20 runs: seeds 100 and 101, five arms, two data sets, evaluated on the validation split (`pilot/`,
`python3 score.py pilot`). No run failed or was repeated. No model has been evaluated on a test split.

| quantity | GoEmotions, seed 100 | seed 101 | ChestMNIST, seed 100 | seed 101 |
|---|---|---|---|---|
| mean AUC over all scored labels, arm A | 0.8411 | 0.8451 | 0.7651 | 0.7646 |
| PPR_H, arm A (weights alone) | 0.1481 | 0.1483 | 0.2438 | 0.2294 |
| PPR_H, arm B (weights, smoothing 0.1 towards 1/2) | 0.9988 | 0.9986 | 0.9999 | 1.0000 |
| smallest PPR of an H label, arm B | 0.9926 | 0.9924 | 0.9997 | 0.9999 |
| PPR_H, arm C (weights, smoothing 0.1 towards 1/(1 + r)) | 0.1674 | 0.1672 | 0.2454 | 0.2304 |
| PPR_H, arm D (smoothing alone) | 0.0003 | 0.0002 | 0.0003 | 0.0003 |
| BA_H, arm A | 0.7574 | 0.7605 | 0.7065 | 0.7074 |
| BA_H, arm B | 0.5008 | 0.5009 | 0.5000 | 0.5000 |
| BA_H, arm C | 0.7610 | 0.7647 | 0.7069 | 0.7079 |
| AUC_H, arm A | 0.8386 | 0.8408 | 0.7869 | 0.7859 |
| AUC_H, arm B | 0.8129 | 0.8136 | 0.7686 | 0.7732 |
| AUC_H, arm C | 0.8372 | 0.8414 | 0.7785 | 0.7818 |
| smallest PPR of an H₂ label, arm B2 (smoothing 0.02) | 0.9998 | 1.0000 | 1.0000 | 1.0000 |
| PPR_X, arm B | 0.9976 | 0.9972 | 0.9999 | 1.0000 |
| PPR_X, arm B2 | 0.4153 | 0.4090 | 0.3547 | 0.3460 |
| BA_X, arm B2 | 0.7266 | 0.7252 | 0.7500 | 0.7478 |

Labels: 16 H on GoEmotions (13 with at least 20
validation positives, 8 in X, 4 in H₂) and 7 H on ChestMNIST (all scored, 4 in X, 1 in H₂).

**Stop rules.** S1 holds (0.75 and 0.65 are asked). S2 holds (0.90 on average and 0.75 for every H label are
asked). S3 holds: the difference between arms C and A is at most 0.02 where 0.20 is allowed. So the test is
registered.

## Registered runs

- Seeds 0, 1, 2, 3, 4 on GoEmotions and 0, 1, 2 on ChestMNIST; five arms each: 40 runs
  (`python3 run_all.py DATA registered`), evaluated on the **test split**, the model after the last epoch.
- Everything else as in the pilot: data, label groups, models, epochs, optimiser, arms.
- A run that stops for a technical reason is started again with the same seed by the same command; its log is
  kept. No run is left out or replaced for its result.
- `python3 score.py registered` scores once: it checks `hashes.txt`, needs all 40 result files, and refuses to
  run if `runs/score.json` exists.

## Predictions

Each line must hold in every registered seed. The numbers come from the pilot by the rule of `pilot_rule.md`
(the margin is three times the gap between the two pilot seeds, at least 0.05 for PPR and BA and 0.01 for AUC).

| | GoEmotions | ChestMNIST |
|---|---|---|
| **P1** every H label has PPR under arm B at least | 0.94 | 0.94 |
| **P1** BA_H under arm B at most | 0.55 | 0.55 |
| **P2** PPR_H under arm A at most | 0.2 | 0.3 |
| **P2** PPR_H under arm D at most | 0.06 | 0.06 |
| **P2** BA_H under arm A at least | 0.70 | 0.65 |
| **P3** absolute difference of PPR_H between arms C and A at most | 0.07 | 0.06 |
| **P3** BA_H under arm C at least that under arm A minus | 0.05 | 0.05 |
| **P4** absolute difference of AUC_H between arm B and arm A, and between arm C and arm A, at most | 0.04 | 0.04 |
| **P5** every H₂ label has PPR under arm B2 at least | 0.94 | 0.95 |
| **P5** PPR_X under arm B minus PPR_X under arm B2 at least | 0.53 | 0.59 |
| **P5** BA_X under arm B2 at least | 0.67 | 0.69 |

Every part of P4 and P5 is registered on both data sets: the pilot gave a meaningful bound for each.

**Verdict.** SUPPORTED if all five predictions hold, each in every seed on both data sets. Otherwise
NOT SUPPORTED, with the number of predictions that hold.

**What would count against the claim.** A rare label that is not predicted present nearly everywhere under the
libraries' combination; a network that decides usefully under that combination; a fix that moves the share of
predicted positives away from the loss with weights alone or costs balanced accuracy; a ranking that changes with
the arm; or a smaller smoothing level that does not release the labels between the two critical ratios.

## Not registered

- The margin in nats. L-204 predicted it and missed its bound; that verdict stands, and the margin is not
  computed here.
- Per-label tables, the M and L groups and F1 at the threshold 0.5 are reported and not scored.
- Nothing is claimed about large models, pretrained models or other optimisers: two small networks trained from
  scratch.

## Files

`hashes.txt` holds the SHA-256 of `README.md`, `pilot_rule.md`, `prereg.md`, `prereg.json`, `data.py`, `train.py`,
`run_all.py` and `score.py`. After the pilot, `run_all.py` gained one step, the check of these hashes before a
registered run; `score.py` implements the rule, was written while the pilot was running, and has not been
changed since the pilot finished.

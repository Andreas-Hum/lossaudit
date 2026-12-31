# How often do public projects pass a class weight and label smoothing to the same loss?

Written by `survey/survey.py report`; no count on this page is typed by hand. The rules are at the top of the script
and were committed before the survey was run. The searches were made on 2026-12-31, and the files were read by
`src/lossaudit/scan.py` with the git hash `72b6f555140e`.

## Counts

Each cell reads: files (distinct contents; repositories). A file *passes both* when a call has a weight and a
smoothing of which neither is switched off, and *sets both* when the smoothing is a number above zero and the weight
is a value where the call is written.

| Library | Search | Language | Files returned | Read | Has a call of the loss | Passes both | Sets both |
|---|---|---|---|---|---|---|---|
| PyTorch | `"CrossEntropyLoss(weight" label_smoothing` | Python | 6676 | 6528 | 6359 (5656; 4311) | 5397 (4815; 3653) | 2665 (2401; 1803) |
| PyTorch | `"CrossEntropyLoss(weight" label_smoothing` | notebooks | 1616 | 1612 | 1526 (1443; 817) | 1257 (1195; 642) | 830 (785; 473) |
| Keras | `CategoricalFocalCrossentropy label_smoothing` | Python | 763 | 759 | 224 (90; 164) | 16 (14; 6) | 0 |
| Keras | `CategoricalFocalCrossentropy label_smoothing` | notebooks | 292 | 292 | 269 (131; 26) | 5 (5; 2) | 5 (5; 2) |
| Keras | `BinaryFocalCrossentropy apply_class_balancing label_smoothing` | Python | 601 | 598 | 188 (42; 177) | 15 (13; 13) | 4 (4; 4) |
| Keras | `BinaryFocalCrossentropy apply_class_balancing label_smoothing` | notebooks | 34 | 34 | 32 (20; 10) | 4 (4; 2) | 4 (4; 2) |
| timm | `BinaryCrossEntropy pos_weight timm` | Python | 292 | 288 | 228 (150; 117) | 208 (142; 116) | 6 (6; 6) |
| timm | `BinaryCrossEntropy pos_weight timm` | notebooks | 8 | 8 | 1 (1; 1) | 1 (1; 1) | 1 (1; 1) |
| timm | `create_classification_loss pos_weight` | Python | 15 | 12 | 2 (2; 2) | 1 (1; 1) | 1 (1; 1) |
| timm | `create_classification_loss pos_weight` | notebooks | 0 | 0 | 0 | 0 | 0 |
| MONAI | `DiceCELoss label_smoothing` | Python | 110 | 105 | 33 (32; 15) | 10 (10; 2) | 8 (8; 1) |
| MONAI | `DiceCELoss label_smoothing` | notebooks | 3 | 3 | 1 (1; 1) | 0 | 0 |
| segmentation_models_pytorch, pytorch_toolbelt | `SoftBCEWithLogitsLoss smooth_factor pos_weight` | Python | 343 | 341 | 30 (28; 17) | 25 (25; 12) | 3 (3; 2) |
| segmentation_models_pytorch, pytorch_toolbelt | `SoftBCEWithLogitsLoss smooth_factor pos_weight` | notebooks | 0 | 0 | 0 | 0 | 0 |
| mmpretrain | `LabelSmoothLoss class_weight` | Python | 182 | 173 | 84 (15; 75) | 9 (6; 4) | 9 (6; 4) |
| mmpretrain | `LabelSmoothLoss class_weight` | notebooks | 0 | 0 | 0 | 0 | 0 |
| mmpretrain | `LabelSmoothLoss pos_weight` | Python | 164 | 159 | 82 (14; 70) | 0 | 0 |
| mmpretrain | `LabelSmoothLoss pos_weight` | notebooks | 0 | 0 | 0 | 0 | 0 |
| **PyTorch** | | both | 8292 | 8140 | 7885 (7099; 5017) | 6654 (6010; 4201) | 3495 (3186; 2221) |
| **Every search** | | both | 10441 | 10274 | 8909 (7604; 5534) | 6943 (6226; 4355) | 3532 (3220; 2242) |

Of the 10441 files, 100 could not be downloaded at the indexed commit and 67 could not be parsed. A file that several
searches return is counted once in the last row. None of the files is in a fork: the code search returned none.

## What the calls fix

The files and repositories of the last row that pass both, each under the first line that one of its calls fits. A
call with a smoothing of zero by default has both in use only when a run changes the default.

| | Files | Repositories |
|---|---|---|
| Sets both where the call is written | 3532 | 2242 |
| A set weight, and a smoothing that is above zero by the file's default | 711 | 465 |
| A set weight, and a smoothing that is zero by the file's default | 345 | 260 |
| The weight or the smoothing is left open | 2355 | 1388 |

## In proportion

For the phrase `CrossEntropyLoss(weight` alone the code search reported 62208 Python files in 3 requests; the search
with `label_smoothing` returned 6676, and in 5397 of them a call passes both and in 2665 a call sets both. For the
phrase `CrossEntropyLoss(weight` alone the code search reported 15424 notebooks in 3 requests; the search with
`label_smoothing` returned 1616, and in 1257 of them a call passes both and in 830 a call sets both. The number for
the phrase alone is GitHub's own estimate.

## Checks on the scan

| Read one by one | In all | Read | As the scan says | Not as the scan says |
|---|---|---|---|---|
| The scan: sets both | 3578 | 60 | 59 | 1 |
| The scan: passes both, with something left open | 3769 | 60 | 60 | 0 |
| The text match has a call and the scan has not | 587 | 60 | 38 | 22 |

The calls are drawn at random with a fixed seed, each distinct content once, and each was read in its file. For the
first two rows the question was whether the call is a call of the library's loss and belongs in the row where the scan
puts it: both set where the call is written, or both passed with something left open. The lines of the table *What the
calls fix* below its first were not checked one by one. For the third row the question was whether the scan was right
to leave the call out: because one of the two is switched off, or because the text is not a call of the library's loss
(a function of the same name in another library, a class of the project's own, a comment, a docstring).

| Not as the scan says | Calls | What the file shows |
|---|---|---|
| The scan: sets both | 1 | The weight is left open: it is a conditional expression with None as one branch, assigned to a name before the call |
| The text match has a call and the scan has not | 8 | Passes both, in a file or a notebook cell that Python cannot parse as it is written |
| The text match has a call and the scan has not | 8 | Passes both, in source text that the file writes into a notebook or a script |
| The text match has a call and the scan has not | 5 | Passes both, in a notebook cell that begins with a cell magic |
| The text match has a call and the scan has not | 1 | Passes both, in a copy of the library's own source, which imports the loss with a relative import |

- The call of the first row that is not as the scan says has its weight written as `w if ... else None` and assigned
  to a name before the call. The scan reads such an expression as left open when it stands in the call itself, and
  read it as a set weight behind a name. The same was seen among the calls of the second row, where it leaves a call
  in its row but can move it between the lines of *What the calls fix*.
- The calls of the third row that are not as the scan says are calls that pass both in code the scan did not read. The
  counts of this page do not hold them, which makes the counts lower on this side.
- A call inside a class or a function that takes the weight and the smoothing as parameters is counted as left open,
  also where the same file fills in a weight and a smoothing above zero.
- After the survey the scan was corrected for what this reading found and a file lets it read: a conditional with None
  as one branch behind a name, a weight that a module registers as a buffer, a value or a default behind a name,
  inside `float()` or before `or`, options that are kept in a namespace, a notebook cell that writes a Python file,
  and a script that keeps the shell lines of a notebook. It still does not read a call in source text that a file
  writes out as a string, in a file or a cell that Python cannot parse, under a cell magic that it does not know, or
  in a copy of a library's own source, and it does not follow a parameter of a function to the places where the
  function is called. The counts of this page are those of the scan as it was run, with the hash given at the top, and
  were not computed again.
- For timm's `BinaryCrossEntropy` the smoothing changes targets that are given as class indices, and targets that are
  given per class only when `smooth_dense=True` is passed. The scan reads neither the kind of target nor that option,
  so the timm rows count calls that pass a `pos_weight` and a smoothing, not only the calls in which the smoothing is
  in effect.

## Limits

- The counts are lower bounds for the searched phrases, not estimates for all public code. The PyTorch search needs
  `weight` as the first written argument of `CrossEntropyLoss`, so a call that names `label_smoothing` first, or the
  function `cross_entropy` in a file without that phrase, was not searched for.
- The code search covers default branches and files below 384 KB, its index is not complete, and its answers change
  from one request to the next. Of the 35 ranges of file sizes that were read, 7 were asked more than once because the
  answer was incomplete, and 0 held more files of one size than the search returns.
- A call that passes both does not tell how large the weights are. How far the decision moves grows with the ratio of
  the weights; the README of the package gives the sizes.
- The scan does not find a loss that a project writes itself, a copy of a library's loss, targets that are smoothed by
  hand, or options that are set in a configuration file.
- Public repositories hold many exercises, course projects and copies. A file here is not a deployed model.

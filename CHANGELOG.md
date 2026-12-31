# Changelog

## Unreleased

- `lossaudit scan PATH ...` and the module `lossaudit.scan`: a scan of Python files and notebooks for calls that
  pass a class weight and label smoothing to the same loss. It knows the twelve calls from seven libraries that
  the audit measured as changing the decision, reads the files without importing or running anything, and says of
  each call whether both are set where it is written or depend on values that the file leaves open. The command
  ends with status 1 when it finds such a call. A call is left out with the comment `# lossaudit: ignore`.
- The one call in `lossaudit.fixes` that hands a weight and a smoothing to PyTorch, taken only when one of the two
  is off, carries that comment.
- A survey of public code with the scan: `survey/survey.py` asks GitHub's code search for files that call the
  losses of the scan, reads each file with the scan and writes `survey/README.md`, with a check of 180 calls that
  were read one by one in their files. The README gives its main counts, and two tests tie the README and the
  page to `survey/results.json`. A note on the page says what was corrected in the scan after the survey; its
  counts are those of the scan as it was run.
- The scan reads a weight that is assigned as `w if ... else None` and passed by its name as left open, as it
  already did where the conditional stands in the call itself. It had read such a weight as set, which the check
  of the survey found.
- The scan reads a notebook cell that begins with `%%writefile NAME.py` (or `%%file NAME.py`) as Python. It had
  passed such a cell over as a cell in another language.
- The scan reads a script that still has the lines of a notebook for the shell or for IPython (`!pip install ...`,
  `%matplotlib inline`), as a notebook that was saved as a script has. It had refused such a file as one that
  cannot be parsed.
- The scan reads `self.register_buffer("weight", w)` as what it makes, the attribute `self.weight`. A weight that a
  module keeps in this way and whose parameter is None by default is now reported as left open; it had been read
  as set.
- The scan reads the default of `.get('name', 0.1)` or `getattr(x, 'name', 0.1)` also through the name that it
  is assigned to, through `float(...)` and through `... or 0.0`, and says it in the note of the call. It had read
  the default only where the `.get` stands in the call itself.
- The scan reads the entries of `SimpleNamespace(...)` and of `argparse.Namespace(...)` as options with their
  defaults, as it reads the entries of a dictionary.
- 90 tests, 33 of them for the scan.
- A label on the audit page is corrected: the row of timm's `BinaryCrossEntropy` with a `pos_weight` per class and
  no smoothing now reads `BinaryCrossEntropy(smoothing=0, pos_weight=w)`. The call was measured with `smoothing=0`,
  while the default of that loss is 0.1, so the old label named another call. No number changed.

## 0.1.0 (2026-12-30)

The first version.

- `lossaudit.check`, `check_binary`, `ask` and `flip_ratio`: what a classification loss written in PyTorch asks a
  model for, found numerically, and whether that answer makes the intended decision.
- `check` and `ask` choose their method by the number of classes: Newton steps from two starts up to 20 classes
  and a first-order method from one start above, so that a thousand classes can be checked on one CPU core
  (`examples/many_classes.py` measures the cost).
- `targets='one_hot'` in `check`, `ask` and `flip_ratio`, for a loss that takes its targets as rows of zeros and
  ones, as losses for soft targets do. Handed the wrong form of targets, the check names the right one.
- The `lossaudit` command: `lossaudit check` and `lossaudit check-binary` check a loss from the terminal and end
  with status 0 when it keeps the decision and 1 when it does not. Without a command it prints the tour.
- A loss that takes scores in double precision and computes in single precision inside, as Keras losses do, is
  recognised and checked in single precision. `Report.asks_for_probabilities` says whether a loss asks for the
  probabilities themselves, as far as the precision of the check shows.
- `lossaudit.fixes`: `cross_entropy`, `binary_cross_entropy_with_logits`, their module forms and `smooth_targets`,
  with label smoothing that keeps the decision under class weights.
- The finding, measured again by the examples: class weights together with label smoothing change the decision in
  PyTorch, Keras, MONAI and timm (`examples/four_libraries.py`) and in segmentation_models_pytorch,
  pytorch_toolbelt and mmpretrain (`examples/more_libraries.py`).
- An audit of 116 calls of classification losses from eight libraries (`audit/audit.py`, which writes
  `audit/README.md`): 86 keep the intended decision and 30 change it, each with its reason.
- A study on two real multi-label data sets, GoEmotions and ChestMNIST, with its registration, every run file and
  its report (`studies/multilabel_real_data/`), and a synthetic demonstration (`examples/trained_model.py`).
- 55 tests: the package against closed forms and PyTorch's own losses, the command, and the files that a release
  is made from. The type hints are checked with mypy and shipped with the package.

# Changelog

## 0.1.0 (2026-12-30)

The first version.

- `lossaudit.check`, `check_binary`, `ask` and `flip_ratio`: what a classification loss written in PyTorch asks a
  model for, found numerically, and whether that answer makes the intended decision.
- `lossaudit.fixes`: `cross_entropy`, `binary_cross_entropy_with_logits`, their module forms and `smooth_targets`,
  with label smoothing that keeps the decision under class weights.
- The finding, measured again by the examples: class weights together with label smoothing change the decision in
  PyTorch, Keras, MONAI and timm (`examples/four_libraries.py`) and in segmentation_models_pytorch,
  pytorch_toolbelt and mmpretrain (`examples/more_libraries.py`).
- A study on two real multi-label data sets, GoEmotions and ChestMNIST, with its registration, every run file and
  its report (`studies/multilabel_real_data/`), and a synthetic demonstration (`examples/trained_model.py`).
- 32 tests against closed forms and PyTorch's own losses. The type hints are checked with mypy and shipped with
  the package.

"""The same pattern in three more libraries: a weight on labels that already carry smoothing mass.

Run:  python examples/more_libraries.py

Only the loss modules of each library are loaded, straight from the files of the installed package, so the rest of
the library and its other dependencies are not needed (`pip install --no-deps <name>` is enough).  For mmpretrain
the decorator that enters a class in the library's registry is replaced by one that does nothing; the loss code
itself runs unchanged.  Libraries that are not installed are skipped.  Every number printed is computed here.
"""
import importlib.metadata as metadata
import importlib.util
import os
import sys
import types

import torch

import losslens
from losslens import fixes

EPS = 0.1


def package_dir(name):
    """Where an installed package lives, without importing it."""
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"{name} is not installed")
    return list(spec.submodule_search_locations)[0]


def load_file(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def version(name):
    try:
        return f"{name} {metadata.version(name)}"
    except metadata.PackageNotFoundError:
        return f"{name} not installed"


def spread(K, ratio=10.0):
    """Weights that rise evenly (on a log scale) from 1 to `ratio`."""
    return ratio ** torch.linspace(0, 1, K, dtype=torch.float64)


def scores_row(label, make):
    cells = []
    for K in (3, 10):
        w = spread(K)
        cells.append(f"{100 * losslens.check(make(w), K, class_weights=w).changed:5.1f}%")
    for K in (3, 10):
        ratio = losslens.flip_ratio(make, K)
        cells.append("  never" if ratio is None else f"{ratio:7.1f}")
    print(f"{label:<80}" + "   ".join(cells), flush=True)


RATIOS = (5.0, 8.0, 10.0, 20.0, 100.0)


def binary_row(label, make, more=None):
    cells = []
    for r in RATIOS:
        rep = losslens.check_binary(make(r), pos_weight=r)
        cells.append(f"{rep.threshold:.4f}" if rep.verdict in ("keeps", "shifted") else "always")
    print(f"{label:<80}" + "   ".join(f"{c:>7}" for c in cells), flush=True)
    if more:
        print(" " * 12 + more, flush=True)


def soft_bce(package):
    """SoftBCEWithLogitsLoss of segmentation_models_pytorch or pytorch_toolbelt, from the file that defines it."""
    module = load_file(f"_{package}_soft_bce", os.path.join(package_dir(package), "losses", "soft_bce.py"))

    def make(r):
        fn = module.SoftBCEWithLogitsLoss(smooth_factor=EPS, pos_weight=torch.tensor(r, dtype=torch.float64),
                                          reduction="none")
        return lambda z, y: fn(z, y)
    return make


def mmpretrain_label_smooth_loss():
    """LabelSmoothLoss of mmpretrain, from the three files that define it."""
    losses_dir = os.path.join(package_dir("mmpretrain"), "models", "losses")

    class Registry:                                  # stands in for the library's registry of model classes
        @staticmethod
        def register_module(*args, **kwargs):
            return lambda cls: cls

    for name in ("mmpretrain", "mmpretrain.models", "mmpretrain.models.losses"):
        package = types.ModuleType(name)
        package.__path__ = [losses_dir] if name.endswith("losses") else []
        sys.modules[name] = package
    registry = types.ModuleType("mmpretrain.registry")
    registry.MODELS = Registry
    sys.modules["mmpretrain.registry"] = registry
    for name in ("utils", "cross_entropy_loss", "label_smooth_loss"):
        module = load_file(f"mmpretrain.models.losses.{name}", os.path.join(losses_dir, name + ".py"))
    return module.LabelSmoothLoss


print(", ".join(version(n) for n in ("torch", "segmentation-models-pytorch", "pytorch-toolbelt", "mmpretrain"))
      + f"; smoothing {EPS}\n")

LabelSmoothLoss = None
try:
    LabelSmoothLoss = mmpretrain_label_smooth_loss()
except (ImportError, OSError) as err:
    print(f"mmpretrain skipped ({err})")

print("Several classes" + " " * 65 + "decisions changed     certain inputs flip")
print(" " * 80 + "(weights 1 to 10)     at weight ratio")
print(" " * 80 + "  K=3     K=10        K=3      K=10")
if LabelSmoothLoss is not None:
    def mm_classes(w):
        fn = LabelSmoothLoss(label_smooth_val=EPS, num_classes=len(w), class_weight=[float(v) for v in w],
                             reduction="none")
        return lambda z, y: fn(z, y)
    scores_row("mmpretrain  LabelSmoothLoss(label_smooth_val=0.1, class_weight=w)", mm_classes)
scores_row("  fix       losslens.fixes.cross_entropy(weight=w, label_smoothing=0.1)",
           lambda w: lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none"))

print("\nOne logit: label probability above which the best answer is positive")
print(" " * 80 + "   ".join(f"{'r = %g' % r:>7}" for r in RATIOS))
print(f"{'            intended: 1 / (1 + pos_weight)':<80}" + "   ".join(f"{1 / (1 + r):7.4f}" for r in RATIOS))
closed = [(1 / (1 + r) - EPS) / (1 - 2 * EPS) for r in RATIOS]
print(f"{'            closed form for targets s and 1 - s: (1/(1 + r) - s) / (1 - 2 s)':<80}"
      + "   ".join(f"{c:7.4f}" if c > 0 else " always" for c in closed))
for package in ("segmentation_models_pytorch", "pytorch_toolbelt"):
    try:
        make = soft_bce(package)
    except (ImportError, OSError) as err:
        print(f"{package} skipped ({err})")
        continue
    if len(package) > 20:
        binary_row(f"{package}  SoftBCEWithLogitsLoss(", make, "smooth_factor=0.1, pos_weight=r)")
    else:
        binary_row(f"{package}  SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight=r)", make)
if LabelSmoothLoss is not None:
    def mm_labels(r):
        # two labels, so that the targets are read as a multi-label matrix; the first one is measured
        fn = LabelSmoothLoss(label_smooth_val=EPS, mode="multi_label", use_sigmoid=True, pos_weight=[r, r],
                             reduction="none")
        return lambda z, y: fn(torch.stack([z, torch.zeros_like(z)], 1), torch.stack([y, torch.zeros_like(y)], 1))[:, 0]
    binary_row("mmpretrain  LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label',", mm_labels, "pos_weight=r)")

# These calls move a share 2 s of every target to 1/2 (targets s and 1 - s).  The fix moves the same share to
# 1 / (1 + r) instead, which is label_smoothing = 2 s in losslens.fixes.
binary_row("  fix       losslens.fixes.binary_cross_entropy_with_logits(",
           lambda r: lambda z, y: fixes.binary_cross_entropy_with_logits(
               z, y, pos_weight=torch.tensor(r, dtype=z.dtype), label_smoothing=2 * EPS, reduction="none"),
           "pos_weight=r, label_smoothing=0.2)")

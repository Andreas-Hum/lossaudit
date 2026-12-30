"""One pattern, four libraries: a weight multiplies a label term that also carries smoothing mass.

Run:  KERAS_BACKEND=torch python examples/four_libraries.py
Libraries that are not installed are skipped.  Every number printed is computed here.
"""

import importlib.metadata as metadata
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
import torch.nn.functional as F

import lossaudit
from lossaudit import fixes

EPS = 0.1
ce = F.cross_entropy


def spread(K, ratio=10.0):
    """Weights that rise evenly (on a log scale) from 1 to `ratio`."""
    return ratio ** torch.linspace(0, 1, K, dtype=torch.float64)


def version(name):
    try:
        return f"{name} {metadata.version(name)}"
    except metadata.PackageNotFoundError:
        return f"{name} not installed"


def scores_row(label, make):
    cells = []
    for K in (3, 10):
        w = spread(K)
        cells.append(f"{100 * lossaudit.check(make(w), K, class_weights=w).changed:5.1f}%")
    for K in (3, 10):
        ratio = lossaudit.flip_ratio(make, K)
        cells.append("  never" if ratio is None else f"{ratio:7.1f}")
    print(f"{label:<80}" + "   ".join(cells), flush=True)


def binary_row(label, make):
    cells = []
    for r in (5.0, 18.0, 20.0, 100.0):
        rep = lossaudit.check_binary(make(r), pos_weight=r)
        cells.append(f"{rep.threshold:.4f}" if rep.verdict in ("keeps", "shifted") else "always")
    print(f"{label:<80}" + "   ".join(f"{c:>7}" for c in cells), flush=True)


print(", ".join(version(n) for n in ("torch", "keras", "monai", "timm")) + f"; smoothing {EPS}\n")
print("Several classes" + " " * 65 + "decisions changed     certain inputs flip")
print(" " * 80 + "(weights 1 to 10)     at weight ratio")
print(" " * 80 + "  K=3     K=10        K=3      K=10")
scores_row(
    "PyTorch  cross_entropy(weight=w, label_smoothing=0.1)",
    lambda w: lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none"),
)
try:
    import keras

    if keras.backend.backend() != "torch":
        raise ImportError("set KERAS_BACKEND=torch")
    focal = keras.losses.CategoricalFocalCrossentropy

    def keras_focal(smoothing, targets):
        def make(w):
            fn = focal(
                from_logits=True,
                gamma=2.0,
                alpha=[float(v) for v in w],
                label_smoothing=smoothing,
                reduction=None,
                dtype="float64",
            )
            return lambda z, y: fn(targets(F.one_hot(y, len(w)).double(), w), z)

        return make

    scores_row(
        "Keras    CategoricalFocalCrossentropy(alpha=w, label_smoothing=0.1)",
        keras_focal(EPS, lambda onehot, w: onehot),
    )
    scores_row(
        "  fix    the same loss without smoothing, on fixes.smooth_targets",
        keras_focal(0.0, lambda onehot, w: fixes.smooth_targets(onehot, w, EPS)),
    )
except ImportError as err:
    print(f"Keras    skipped ({err})")
try:
    from monai.losses import DiceCELoss

    def monai_ce(w):
        fn = DiceCELoss(to_onehot_y=True, softmax=True, weight=w, reduction="sum", label_smoothing=EPS)
        return torch.func.vmap(lambda z, t: fn.ce(z[None, :, None], t[None, None, None]))

    scores_row("MONAI    DiceCELoss(weight=w, label_smoothing=0.1), cross-entropy part", monai_ce)
except ImportError as err:
    print(f"MONAI    skipped ({err})")
scores_row(
    "  fix    lossaudit.fixes.cross_entropy(weight=w, label_smoothing=0.1)",
    lambda w: lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none"),
)

print("\nOne logit: label probability above which the best answer is positive")
print(" " * 80 + "  r = 5    r = 18    r = 20   r = 100")
print(f"{'         intended: 1 / (1 + pos_weight)':<80}" + "   ".join(f"{1 / (1 + r):7.4f}" for r in (5, 18, 20, 100)))
try:
    from timm.loss import create_classification_loss

    def timm_bce(r):
        fn = create_classification_loss("bce", multi_label=True, smoothing=EPS, pos_weight=r)
        fn.reduction = "none"
        return lambda z, y: fn(z[:, None], y[:, None]).reshape(-1)

    binary_row("timm     create_classification_loss('bce', multi_label=True,", timm_bce)
    print("           smoothing=0.1, pos_weight=r)")
except ImportError as err:
    print(f"timm     skipped ({err})")
binary_row(
    "  fix    lossaudit.fixes.binary_cross_entropy_with_logits(",
    lambda r: (
        lambda z, y: fixes.binary_cross_entropy_with_logits(
            z, y, pos_weight=torch.tensor(r, dtype=z.dtype), label_smoothing=EPS, reduction="none"
        )
    ),
)
print("           pos_weight=r, label_smoothing=0.1)")

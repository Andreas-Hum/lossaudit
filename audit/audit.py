"""What common classification losses ask for: the audit behind `audit/README.md`.

Run:  python audit/audit.py                 (a few minutes on one CPU core)
      python audit/audit.py timm MONAI      (only these libraries; prints the page and leaves the file alone)

Every row is one call of a library loss with one setting of its options.  A loss on several classes is given to
`lossaudit.check` at 3 and at 10 classes.  Where the call takes class weights they rise evenly on a log scale from
1 to 10, and `lossaudit.flip_ratio` searches for the weight ratio at which an input that is certainly one class is
decided as another.  A loss on one logit is given to `lossaudit.check_binary`.  The tables are written to
`audit/README.md` together with the installed version of every library; nothing in that file is typed by hand.

Libraries that are not installed are left out.  For segmentation_models_pytorch, pytorch_toolbelt and mmpretrain
only the loss modules are loaded, straight from the files of the installed package, so the rest of the library and
its other dependencies are not needed (`pip install --no-deps <name>` is enough).  For mmpretrain the decorator
that enters a class in the library's registry is replaced by one that does nothing, and for pytorch_toolbelt the
decorator that marks a function as deprecated; the loss code itself runs unchanged.
"""

import importlib.metadata as metadata
import importlib.util
import math
import os
import sys
import time
import types

os.environ.setdefault("KERAS_BACKEND", "torch")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import lossaudit  # noqa: E402
from lossaudit import fixes  # noqa: E402

torch.set_num_threads(1)

EPS = 0.1  # the smoothing in every smoothed call
RATIOS = (5.0, 20.0)  # pos_weight below and above the value at which the flawed losses answer positive for every input
ROWS: list = []
MISSING: list = []

# Why a call changes the decision.  A row whose decision changes without one of these reasons is listed as unexplained.
WEIGHT = "a weight multiplies labels that carry smoothing mass"
TERM = "the weight multiplies the whole term of a class, for absent labels as well as for present ones"
ODDS = "one logit per class: the weights act on the odds of each class"
DESIGN = "by design: the loss treats present and absent labels differently"
RARE = "by design: the loss moves the threshold of a rare label"

FIX = "the fix in this package"  # the note of a row that calls `lossaudit.fixes`


# ------------------------------------------------------------------------------------------------ measuring


def spread(K, ratio=10.0):
    """Weights that rise evenly (on a log scale) from 1 to `ratio`."""
    return ratio ** torch.linspace(0, 1, K, dtype=torch.float64)


def record(row, started):
    row["seconds"] = time.perf_counter() - started
    ROWS.append(row)
    print(f"{row['library']:<28}{row['seconds']:6.1f} s   {verdict(row):<16} {row['call']}", flush=True)


def classes(library, call, make, weights=None, note="", why="", also_plain=False):
    """A loss on several classes.  `make(w)` returns loss(scores [M, K], class indices [M]) -> one value per example.

    weights     None: the call takes no class weights; the intended decision is the most probable class.
                'w': the call takes the class weights w; the intended decision is the largest w[k] p[k].
                a function of K: the call sets these class weights itself (`make` is then given None).
    also_plain  measure the decision against the most probable class as well, for the note of the row.
    """
    started = time.perf_counter()
    rule = "the largest `w[k] * p[k]`" if weights else "the most probable class"
    row = {"library": library, "kind": "classes", "call": call, "note": note, "why": why, "rule": rule}
    try:
        for K in (3, 10):
            w = spread(K) if weights == "w" else weights(K) if weights else None
            loss = make(w if weights == "w" else None)
            row[K] = lossaudit.check(loss, K, class_weights=w)
            if also_plain:
                row.setdefault("against the most probable class", []).append(lossaudit.check(loss, K).changed)
        if weights == "w":
            row["flips at"] = [lossaudit.flip_ratio(make, K) for K in (3, 10)]
    except Exception as err:  # a library that changed its interface is reported in the table, not hidden
        row["error"] = f"{type(err).__name__}: {err}"
    record(row, started)


def logit(library, call, loss, pos_weight=None, intended=None, note="", why=""):
    """A loss on one logit.  `loss(logits [M], targets [M] of zeros and ones)` -> one value per example."""
    started = time.perf_counter()
    row = {"library": library, "kind": "logit", "call": call, "note": note, "why": why}
    try:
        row["report"] = lossaudit.check_binary(loss, pos_weight=pos_weight, intended=intended)
    except Exception as err:
        row["error"] = f"{type(err).__name__}: {err}"
    record(row, started)


def verdict(row):
    if "error" in row:
        return "not checked"
    if row["kind"] == "logit":
        return row["report"].verdict
    kept = all(row[K].keeps_decision for K in (3, 10)) and not any(row.get("flips at", ()))
    return "keeps" if kept else "changes"


# ------------------------------------------------------------------------------------------------ helpers


def one_hot(y, z):
    return F.one_hot(y, z.shape[1]).to(z.dtype)


def uniform(y, z):
    """One-hot targets smoothed towards the uniform distribution."""
    return (1 - EPS) * one_hot(y, z) + EPS / z.shape[1]


def half(y):
    """Targets of one label smoothed towards one half."""
    return y * (1 - EPS) + EPS / 2


def per_example(loss):
    """For a loss that only returns a mean: its value on each example."""
    return torch.func.vmap(lambda z, y: loss(z[None], y[None]))


def version(*names):
    out = []
    for name in names:
        try:
            out.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return ", ".join(out)


def package_dir(name):
    """Where an installed package lives, without importing it."""
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"No module named '{name}'")
    return list(spec.submodule_search_locations)[0]


def loss_modules(folder, files, stand_ins=None):
    """Modules of an installed library, loaded from their files.  `folder` is the dotted name of their package."""
    parts = folder.split(".")
    path = os.path.join(package_dir(parts[0]), *parts[1:])
    for i in range(1, len(parts) + 1):
        package = types.ModuleType(".".join(parts[:i]))
        package.__path__ = [path] if i == len(parts) else []
        sys.modules[package.__name__] = package
    for name, contents in (stand_ins or {}).items():
        module = types.ModuleType(name)
        vars(module).update(contents)
        sys.modules[name] = module
    loaded = {}
    for name in files:
        spec = importlib.util.spec_from_file_location(f"{folder}.{name}", os.path.join(path, name + ".py"))
        loaded[name] = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = loaded[name]
        spec.loader.exec_module(loaded[name])
    return loaded


# ------------------------------------------------------------------------------------------------ the calls


def pytorch():
    lib = "PyTorch"
    ce, bce = F.cross_entropy, F.binary_cross_entropy_with_logits
    classes(lib, "F.cross_entropy(z, y)", lambda w: lambda z, y: ce(z, y, reduction="none"))
    classes(
        lib,
        "F.cross_entropy(z, y, label_smoothing=0.1)",
        lambda w: lambda z, y: ce(z, y, label_smoothing=EPS, reduction="none"),
    )
    classes(lib, "F.cross_entropy(z, y, weight=w)", lambda w: lambda z, y: ce(z, y, weight=w, reduction="none"), "w")
    classes(
        lib,
        "F.cross_entropy(z, y, weight=w, label_smoothing=0.1)",
        lambda w: lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none"),
        "w",
        why=WEIGHT,
    )
    classes(
        lib,
        "F.cross_entropy(z, t, weight=w) on targets t smoothed uniformly",
        lambda w: lambda z, y: ce(z, uniform(y, z), weight=w, reduction="none"),
        "w",
        why=WEIGHT,
    )
    classes(
        lib,
        "lossaudit.fixes.cross_entropy(z, y, weight=w, label_smoothing=0.1)",
        lambda w: lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none"),
        "w",
        note=FIX,
    )
    classes(
        lib,
        "F.nll_loss(F.log_softmax(z, 1), y, weight=w)",
        lambda w: lambda z, y: F.nll_loss(F.log_softmax(z, 1), y, weight=w, reduction="none"),
        "w",
    )
    classes(
        lib,
        "F.kl_div(F.log_softmax(z, 1), t) on targets t smoothed uniformly",
        lambda w: lambda z, y: F.kl_div(F.log_softmax(z, 1), uniform(y, z), reduction="none").sum(1),
    )
    classes(
        lib, "F.multi_margin_loss(z, y, p=2)", lambda w: lambda z, y: F.multi_margin_loss(z, y, p=2, reduction="none")
    )

    logit(lib, "F.binary_cross_entropy_with_logits(z, y)", lambda z, y: bce(z, y, reduction="none"))
    logit(
        lib,
        "F.binary_cross_entropy_with_logits(z, y, weight=3)",
        lambda z, y: bce(z, y, weight=torch.tensor(3.0, dtype=z.dtype), reduction="none"),
    )
    for r in RATIOS:
        logit(
            lib,
            f"F.binary_cross_entropy_with_logits(z, y, pos_weight={r:g})",
            lambda z, y, r=r: bce(z, y, pos_weight=torch.tensor(r, dtype=z.dtype), reduction="none"),
            pos_weight=r,
        )
    for r in RATIOS:
        logit(
            lib,
            f"F.binary_cross_entropy_with_logits(z, t, pos_weight={r:g}) on targets t smoothed towards 1/2",
            lambda z, y, r=r: bce(z, half(y), pos_weight=torch.tensor(r, dtype=z.dtype), reduction="none"),
            pos_weight=r,
            why=WEIGHT,
        )
    for r in RATIOS:
        logit(
            lib,
            f"lossaudit.fixes.binary_cross_entropy_with_logits(z, y, pos_weight={r:g}, label_smoothing=0.1)",
            lambda z, y, r=r: fixes.binary_cross_entropy_with_logits(
                z, y, pos_weight=torch.tensor(r, dtype=z.dtype), label_smoothing=EPS, reduction="none"
            ),
            pos_weight=r,
            note=FIX,
        )
    logit(
        lib,
        "F.multilabel_soft_margin_loss(z, y, weight=3)",
        lambda z, y: F.multilabel_soft_margin_loss(
            z[:, None], y[:, None], weight=torch.tensor([3.0], dtype=z.dtype), reduction="none"
        ),
    )
    logit(lib, "F.soft_margin_loss(z, 2 * y - 1)", lambda z, y: F.soft_margin_loss(z, 2 * y - 1, reduction="none"))


def torchvision():
    from torchvision.ops import sigmoid_focal_loss as focal

    lib = "torchvision"
    logit(
        lib,
        "sigmoid_focal_loss(z, y, alpha=-1, gamma=2)",
        lambda z, y: focal(z, y, alpha=-1, gamma=2.0, reduction="none"),
    )
    logit(
        lib,
        "sigmoid_focal_loss(z, y, alpha=0.25, gamma=2)",
        lambda z, y: focal(z, y, alpha=0.25, gamma=2.0, reduction="none"),
        intended=0.75,
    )
    logit(
        lib,
        "sigmoid_focal_loss(z, t, alpha=0.25, gamma=2) on targets t smoothed towards 1/2",
        lambda z, y: focal(z, half(y), alpha=0.25, gamma=2.0, reduction="none"),
        intended=0.75,
        why=WEIGHT,
    )


def keras():
    import keras

    if keras.backend.backend() != "torch":
        raise ImportError("set KERAS_BACKEND=torch")
    lib, kl = "Keras", keras.losses

    def on_scores(build, sparse=False, probabilities=False, in_fit=False):
        """build(w) is the Keras loss.  in_fit: `class_weight` in `fit()` multiplies each example by its weight."""

        def make(w):
            fn = build(w)

            def loss(z, y):
                out = fn(y if sparse else one_hot(y, z), torch.softmax(z, 1) if probabilities else z)
                return out * w.to(out.dtype)[y] if in_fit else out

            return loss

        return make

    def cce(**options):
        return lambda w: kl.CategoricalCrossentropy(from_logits=True, reduction=None, **options)

    def focal(alpha, **options):
        return lambda w: kl.CategoricalFocalCrossentropy(
            from_logits=True,
            gamma=2.0,
            alpha=alpha if w is None else [float(v) for v in w],
            reduction=None,
            **options,
        )

    def sparse_focal(alpha):
        return lambda w: kl.SparseCategoricalFocalCrossentropy(
            from_logits=True, gamma=2.0, alpha=alpha if w is None else [float(v) for v in w], reduction=None
        )

    classes(lib, "CategoricalCrossentropy(from_logits=True)", on_scores(cce()))
    classes(lib, "CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)", on_scores(cce(label_smoothing=EPS)))
    classes(
        lib,
        "CategoricalCrossentropy(from_logits=True, label_smoothing=0.1) with class_weight=w in fit()",
        on_scores(cce(label_smoothing=EPS), in_fit=True),
        "w",
        note="`fit` multiplies the loss of each example by the weight of its label",
    )
    classes(
        lib,
        "SparseCategoricalCrossentropy(from_logits=True)",
        on_scores(lambda w: kl.SparseCategoricalCrossentropy(from_logits=True, reduction=None), sparse=True),
    )
    classes(
        lib,
        "KLDivergence() on targets smoothed uniformly",
        lambda w: lambda z, y: kl.KLDivergence(reduction=None)(uniform(y, z), torch.softmax(z, 1)),
    )
    classes(lib, "CategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2)", on_scores(focal(0.25)))
    classes(
        lib,
        "CategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2, label_smoothing=0.1)",
        on_scores(focal(0.25, label_smoothing=EPS)),
    )
    classes(lib, "CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2)", on_scores(focal(None)), "w")
    classes(
        lib,
        "CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2, label_smoothing=0.1)",
        on_scores(focal(None, label_smoothing=EPS)),
        "w",
        why=WEIGHT,
    )

    def focal_fixed(w):
        fn = focal(None)(w)
        return lambda z, y: fn(fixes.smooth_targets(one_hot(y, z), w, EPS), z)

    classes(
        lib,
        "CategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2) on lossaudit.fixes.smooth_targets",
        focal_fixed,
        "w",
        note=FIX,
    )
    classes(
        lib,
        "SparseCategoricalFocalCrossentropy(from_logits=True, alpha=0.25, gamma=2)",
        on_scores(sparse_focal(0.25), sparse=True),
    )
    classes(
        lib,
        "SparseCategoricalFocalCrossentropy(from_logits=True, alpha=w, gamma=2)",
        on_scores(sparse_focal(None), sparse=True),
        "w",
    )
    classes(
        lib,
        "CategoricalGeneralizedCrossEntropy(q=0.5)",
        on_scores(
            lambda w: kl.CategoricalGeneralizedCrossEntropy(q=0.5, reduction=None), sparse=True, probabilities=True
        ),
    )

    def one(fn, positive=None):
        """positive: `class_weight={0: 1, 1: positive}` in `fit()`."""

        def loss(z, y):
            out = fn(y[:, None], z[:, None])
            return out if positive is None else out * (1 + (positive - 1) * y).to(out.dtype)

        return loss

    def binary(**options):
        return kl.BinaryCrossentropy(from_logits=True, reduction=None, **options)

    def binary_focal(**options):
        return kl.BinaryFocalCrossentropy(from_logits=True, gamma=2.0, reduction=None, **options)

    logit(lib, "BinaryCrossentropy(from_logits=True)", one(binary()))
    logit(lib, "BinaryCrossentropy(from_logits=True, label_smoothing=0.1)", one(binary(label_smoothing=EPS)))
    for r in RATIOS:
        logit(
            lib,
            f"BinaryCrossentropy(from_logits=True, label_smoothing=0.1) with class_weight={{0: 1, 1: {r:g}}} in fit()",
            one(binary(label_smoothing=EPS), positive=r),
            pos_weight=r,
            note="`fit` multiplies the loss of each example by the weight of its label",
        )
    logit(lib, "BinaryFocalCrossentropy(from_logits=True, gamma=2)", one(binary_focal()))
    logit(
        lib,
        "BinaryFocalCrossentropy(from_logits=True, gamma=2, label_smoothing=0.1)",
        one(binary_focal(label_smoothing=EPS)),
    )
    logit(
        lib,
        "BinaryFocalCrossentropy(from_logits=True, gamma=2, apply_class_balancing=True, alpha=0.25)",
        one(binary_focal(apply_class_balancing=True, alpha=0.25)),
        intended=0.75,
    )
    logit(
        lib,
        "BinaryFocalCrossentropy(from_logits=True, gamma=2, apply_class_balancing=True, alpha=0.25, "
        "label_smoothing=0.1)",
        one(binary_focal(apply_class_balancing=True, alpha=0.25, label_smoothing=EPS)),
        intended=0.75,
        why=WEIGHT,
    )
    logit(lib, "Hinge()", one(kl.Hinge(reduction=None)))
    logit(lib, "SquaredHinge()", one(kl.SquaredHinge(reduction=None)))


def timm():
    import timm.loss as tl

    lib = "timm"
    classes(lib, "LabelSmoothingCrossEntropy(0.1)", lambda w: per_example(tl.LabelSmoothingCrossEntropy(EPS)))

    def soft_target(w):
        fn = per_example(tl.SoftTargetCrossEntropy())
        return lambda z, y: fn(z, uniform(y, z))

    classes(lib, "SoftTargetCrossEntropy() on targets smoothed uniformly", soft_target)
    for epsilon in (2.0, -1.0):
        for smoothing in (0.0, EPS):
            fn = tl.PolyCrossEntropy(epsilon=epsilon, smoothing=smoothing, reduction="none")
            classes(lib, f"PolyCrossEntropy(epsilon={epsilon:g}, smoothing={smoothing:g})", lambda w, fn=fn: fn.forward)
    for smoothing in (0.0, EPS):
        fn = tl.AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps=smoothing, reduction="none")
        classes(
            lib,
            f"AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps={smoothing:g})",
            lambda w, fn=fn: fn.forward,
        )

    def one_per_class(smoothing, pos_weight=None):
        def make(w):
            weight = pos_weight if w is None else w
            fn = tl.BinaryCrossEntropy(smoothing=smoothing, reduction="none", pos_weight=weight)
            return lambda z, y: fn(z, y).sum(1)

        return make

    classes(lib, "BinaryCrossEntropy(smoothing=0.1) on class indices", one_per_class(EPS))
    classes(lib, "BinaryCrossEntropy(smoothing=0.1, pos_weight=20) on class indices", one_per_class(EPS, 20.0))
    classes(lib, "BinaryCrossEntropy(smoothing=0, pos_weight=w) on class indices", one_per_class(0.0), "w", why=ODDS)
    classes(
        lib, "BinaryCrossEntropy(smoothing=0.1, pos_weight=w) on class indices", one_per_class(EPS), "w", why=WEIGHT
    )

    def factory(name, **options):
        fn = tl.create_classification_loss(name, multi_label=True, **options)
        fn.reduction = "none"
        return lambda z, y: fn(z[:, None], y[:, None]).reshape(-1)

    start = "create_classification_loss('{}', multi_label=True{})"
    logit(lib, start.format("bce", ""), factory("bce"))
    logit(lib, start.format("bce", ", smoothing=0.1"), factory("bce", smoothing=EPS))
    logit(lib, start.format("bce", ", class_weight=3"), factory("bce", class_weight=3.0))
    for r in RATIOS:
        logit(lib, start.format("bce", f", pos_weight={r:g}"), factory("bce", pos_weight=r), pos_weight=r)
    for r in RATIOS:
        logit(
            lib,
            start.format("bce", f", smoothing=0.1, pos_weight={r:g}"),
            factory("bce", smoothing=EPS, pos_weight=r),
            pos_weight=r,
            why=WEIGHT,
        )
    logit(lib, start.format("asl", ""), factory("asl"), why=DESIGN)
    logit(lib, start.format("asl", ", asl_clip=0"), factory("asl", asl_clip=0.0), why=DESIGN)
    logit(lib, start.format("asl", ", smoothing=0.1"), factory("asl", smoothing=EPS), why=DESIGN)
    logit(lib, start.format("asl", ", pos_weight=5"), factory("asl", pos_weight=5.0), pos_weight=5.0, why=DESIGN)
    logit(lib, start.format("poly", ""), factory("poly"))
    logit(lib, start.format("poly", ", smoothing=0.1"), factory("poly", smoothing=EPS))
    logit(
        lib,
        start.format("poly", ", poly_gamma=2, poly_alpha=0.25"),
        factory("poly", poly_gamma=2.0, poly_alpha=0.25),
        intended=0.75,
    )
    logit(
        lib,
        start.format("poly", ", poly_gamma=2, poly_alpha=0.25, smoothing=0.1"),
        factory("poly", poly_gamma=2.0, poly_alpha=0.25, smoothing=EPS),
        intended=0.75,
        why=WEIGHT,
    )
    for frequency in (0.5, 0.05):
        logit(
            lib,
            start.format("db", f", class_counts=[{1000 * frequency:g}], num_samples=1000"),
            factory("db", class_counts=[1000 * frequency], num_samples=1000),
            note="one label alone; the loss also weights examples by the labels that occur together",
            why=RARE,
        )


def monai():
    from monai.losses import DiceCELoss, FocalLoss

    lib = "MONAI"

    def focal(**options):
        def make(w):
            more = {} if w is None else {"weight": w}
            fn = FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2.0, reduction="none", **options, **more)
            return lambda z, y: fn(z[:, :, None], y[:, None, None]).sum((1, 2))

        return make

    def dice_ce(**options):
        def make(w):
            fn = DiceCELoss(to_onehot_y=True, softmax=True, weight=w, reduction="sum", **options)
            return torch.func.vmap(lambda z, y: fn.ce(z[None, :, None], y[None, None, None]))

        return make

    classes(lib, "FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2)", focal())
    classes(lib, "FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, weight=w)", focal(), "w")
    classes(
        lib,
        "FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2, alpha=0.75)",
        focal(alpha=0.75),
        lambda K: torch.tensor([0.25] + [0.75] * (K - 1), dtype=torch.float64),
        note="alpha weights the first class 1 - alpha and every other class alpha",
    )
    classes(lib, "DiceCELoss(softmax=True, weight=w), its cross-entropy part", dice_ce(), "w")
    classes(
        lib,
        "DiceCELoss(softmax=True, weight=w, label_smoothing=0.1), its cross-entropy part",
        dice_ce(label_smoothing=EPS),
        "w",
        why=WEIGHT,
    )

    def one(**options):
        fn = FocalLoss(use_softmax=False, gamma=2.0, reduction="none", **options)
        return lambda z, y: fn(z[:, None, None], y[:, None, None]).sum((1, 2))

    logit(lib, "FocalLoss(use_softmax=False, gamma=2)", one())
    logit(lib, "FocalLoss(use_softmax=False, gamma=2, alpha=0.25)", one(alpha=0.25), intended=0.75)


def soft_bce_rows(lib, SoftBCEWithLogitsLoss):
    """The same class is in segmentation_models_pytorch and in pytorch_toolbelt."""

    def make(**options):
        fn = SoftBCEWithLogitsLoss(reduction="none", **options)
        return lambda z, y: fn(z, y)

    logit(lib, "SoftBCEWithLogitsLoss()", make())
    logit(lib, "SoftBCEWithLogitsLoss(smooth_factor=0.1)", make(smooth_factor=EPS))
    for r in RATIOS:
        logit(
            lib,
            f"SoftBCEWithLogitsLoss(pos_weight={r:g})",
            make(pos_weight=torch.tensor(r, dtype=torch.float64)),
            pos_weight=r,
        )
    for r in RATIOS:
        logit(
            lib,
            f"SoftBCEWithLogitsLoss(smooth_factor=0.1, pos_weight={r:g})",
            make(smooth_factor=EPS, pos_weight=torch.tensor(r, dtype=torch.float64)),
            pos_weight=r,
            why=WEIGHT,
        )


def segmentation_models_pytorch():
    lib = "segmentation_models_pytorch"
    m = loss_modules(f"{lib}.losses", ["constants", "_functional", "soft_bce", "soft_ce", "focal"])
    SoftCrossEntropyLoss, FocalLoss = m["soft_ce"].SoftCrossEntropyLoss, m["focal"].FocalLoss

    classes(
        lib,
        "SoftCrossEntropyLoss(smooth_factor=0.1)",
        lambda w: SoftCrossEntropyLoss(smooth_factor=EPS, reduction="none").forward,
    )

    def focal(w):
        return per_example(FocalLoss("multiclass", gamma=2.0, class_weights=None if w is None else w.tolist()))

    classes(lib, "FocalLoss('multiclass', gamma=2)", focal, note="one logit per class")
    classes(lib, "FocalLoss('multiclass', gamma=2, class_weights=w)", focal, "w", why=TERM, also_plain=True)
    soft_bce_rows(lib, m["soft_bce"].SoftBCEWithLogitsLoss)
    logit(lib, "FocalLoss('binary', gamma=2)", FocalLoss("binary", gamma=2.0, reduction="none").forward)
    logit(
        lib,
        "FocalLoss('binary', alpha=0.25, gamma=2)",
        FocalLoss("binary", alpha=0.25, gamma=2.0, reduction="none").forward,
        intended=0.75,
    )


def pytorch_toolbelt():
    lib = "pytorch_toolbelt"
    m = loss_modules(
        f"{lib}.losses",
        ["functional", "soft_bce", "soft_ce", "focal", "bitempered_loss"],
        {f"{lib}.utils": {"pytorch_toolbelt_deprecated": lambda reason: lambda function: function}},
    )
    SoftCrossEntropyLoss = m["soft_ce"].SoftCrossEntropyLoss
    BinaryFocalLoss, CrossEntropyFocalLoss = m["focal"].BinaryFocalLoss, m["focal"].CrossEntropyFocalLoss
    BiTemperedLogisticLoss = m["bitempered_loss"].BiTemperedLogisticLoss

    classes(
        lib,
        "SoftCrossEntropyLoss(smooth_factor=0.1)",
        lambda w: SoftCrossEntropyLoss(smooth_factor=EPS, reduction="none").forward,
    )
    classes(lib, "CrossEntropyFocalLoss(gamma=2)", lambda w: CrossEntropyFocalLoss(gamma=2.0, reduction="none").forward)

    def focal(w):
        return CrossEntropyFocalLoss(gamma=2.0, reduction="none", class_weights=w).forward

    classes(lib, "CrossEntropyFocalLoss(gamma=2, class_weights=w)", focal, "w", why=TERM, also_plain=True)
    for smoothing in (0.0, EPS):
        classes(
            lib,
            f"BiTemperedLogisticLoss(t1=0.8, t2=1.2, smoothing={smoothing:g})",
            lambda w, s=smoothing: BiTemperedLogisticLoss(t1=0.8, t2=1.2, smoothing=s, reduction="none").forward,
        )
    soft_bce_rows(lib, m["soft_bce"].SoftBCEWithLogitsLoss)
    logit(lib, "BinaryFocalLoss(gamma=2)", BinaryFocalLoss(gamma=2.0, reduction="none").forward)
    logit(
        lib,
        "BinaryFocalLoss(alpha=0.25, gamma=2)",
        BinaryFocalLoss(alpha=0.25, gamma=2.0, reduction="none").forward,
        intended=0.75,
    )


def mmpretrain():
    lib = "mmpretrain"

    class Registry:  # stands in for the library's registry of model classes
        @staticmethod
        def register_module(*args, **kwargs):
            return lambda cls: cls

    m = loss_modules(
        f"{lib}.models.losses",
        ["utils", "cross_entropy_loss", "label_smooth_loss", "focal_loss", "asymmetric_loss"],
        {f"{lib}.registry": {"MODELS": Registry}},
    )
    CrossEntropyLoss = m["cross_entropy_loss"].CrossEntropyLoss
    LabelSmoothLoss = m["label_smooth_loss"].LabelSmoothLoss
    FocalLoss, AsymmetricLoss = m["focal_loss"].FocalLoss, m["asymmetric_loss"].AsymmetricLoss

    def listed(w):
        return None if w is None else [float(v) for v in w]

    def soft(w):
        fn = CrossEntropyLoss(use_soft=True, class_weight=listed(w), reduction="none")
        return lambda z, y: fn(z, uniform(y, z))

    def smooth(**options):
        return lambda w: (
            lambda z, y: LabelSmoothLoss(
                label_smooth_val=EPS, num_classes=z.shape[1], class_weight=listed(w), reduction="none", **options
            )(z, y)
        )

    classes(lib, "CrossEntropyLoss()", lambda w: CrossEntropyLoss(reduction="none").forward)
    classes(
        lib,
        "CrossEntropyLoss(class_weight=w)",
        lambda w: CrossEntropyLoss(class_weight=listed(w), reduction="none").forward,
        "w",
    )
    classes(lib, "CrossEntropyLoss(use_soft=True, class_weight=w) on targets smoothed uniformly", soft, "w", why=WEIGHT)
    classes(lib, "LabelSmoothLoss(label_smooth_val=0.1)", smooth())
    classes(lib, "LabelSmoothLoss(label_smooth_val=0.1, mode='classy_vision')", smooth(mode="classy_vision"))
    classes(lib, "LabelSmoothLoss(label_smooth_val=0.1, class_weight=w)", smooth(), "w", why=WEIGHT)

    def two_labels(fn):
        """Two labels, so that the targets are read as a multi-label matrix; the first one is measured."""
        return lambda z, y: fn(torch.stack([z, torch.zeros_like(z)], 1), torch.stack([y, torch.zeros_like(y)], 1))[:, 0]

    logit(lib, "CrossEntropyLoss(use_sigmoid=True)", two_labels(CrossEntropyLoss(use_sigmoid=True, reduction="none")))
    for r in RATIOS:
        logit(
            lib,
            f"CrossEntropyLoss(use_sigmoid=True, pos_weight={r:g})",
            two_labels(CrossEntropyLoss(use_sigmoid=True, pos_weight=[r, r], reduction="none")),
            pos_weight=r,
        )
    logit(
        lib,
        "LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label')",
        two_labels(LabelSmoothLoss(label_smooth_val=EPS, mode="multi_label", use_sigmoid=True, reduction="none")),
    )
    for r in RATIOS:
        logit(
            lib,
            f"LabelSmoothLoss(label_smooth_val=0.1, mode='multi_label', pos_weight={r:g})",
            two_labels(
                LabelSmoothLoss(
                    label_smooth_val=EPS, mode="multi_label", use_sigmoid=True, pos_weight=[r, r], reduction="none"
                )
            ),
            pos_weight=r,
            why=WEIGHT,
        )
    logit(
        lib,
        "FocalLoss(gamma=2, alpha=0.25)",
        two_labels(FocalLoss(gamma=2.0, alpha=0.25, reduction="none")),
        intended=0.75,
    )
    logit(lib, "AsymmetricLoss()", two_labels(AsymmetricLoss(reduction="none")), why=DESIGN)
    logit(lib, "AsymmetricLoss(clip=0)", two_labels(AsymmetricLoss(clip=0.0, reduction="none")), why=DESIGN)


LIBRARIES = {
    "PyTorch": (pytorch, ("torch",)),
    "torchvision": (torchvision, ("torchvision",)),
    "Keras": (keras, ("keras",)),
    "timm": (timm, ("timm",)),
    "MONAI": (monai, ("monai",)),
    "segmentation_models_pytorch": (segmentation_models_pytorch, ("segmentation-models-pytorch",)),
    "pytorch_toolbelt": (pytorch_toolbelt, ("pytorch-toolbelt",)),
    "mmpretrain": (mmpretrain, ("mmpretrain",)),
}


# ------------------------------------------------------------------------------------------------ the page

REASONS = (WEIGHT, TERM, ODDS, DESIGN, RARE, "unexplained")

EXPLAINED = {
    WEIGHT: "**A weight multiplies labels that carry smoothing mass.**  This is the finding described in the "
    "[README](../README.md#the-finding).  With label smoothing, every class gets a little label mass at every "
    "input, and a class weight, a `pos_weight` or an `alpha` multiplies that mass as well, so the loss stops "
    "asking for the weighted decision.  The rows marked *" + FIX + "* show the same settings with `lossaudit.fixes`.",
    TERM: "**The weight multiplies the whole term of a class.**  In these focal losses the weight of a class "
    "multiplies what the class costs where it is the label and also what it costs where it is not.  It is "
    "therefore not the cost of missing that class, and the decision is not the weighted one.  The note of each "
    "row says how the decision compares with the most probable class.",
    ODDS: "**One logit per class.**  A `pos_weight` per class moves the threshold of each class on its own.  The "
    "class with the largest score is then the one with the largest `w[k] * p[k] / (1 - p[k])`, which is not "
    "always the one with the largest `w[k] * p[k]`.",
    DESIGN: "**By design.**  Asymmetric and distribution-balanced losses move the threshold on purpose.  Their "
    "rows record where it ends up.",
}
EXPLAINED[RARE] = EXPLAINED[DESIGN]

FROM_FILES = "Only the loss modules were loaded, from the files of the installed package."
ABOUT = {
    "Keras": "Run on the torch backend.",
    "segmentation_models_pytorch": FROM_FILES,
    "pytorch_toolbelt": FROM_FILES,
    "mmpretrain": FROM_FILES,
}

NOT_COVERED = """\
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
"""


def code(call):
    return "`" + call.replace("|", "\\|") + "`"


def reason(row):
    return row["why"] or "unexplained"


def remarks(row, changed, extra=()):
    out = [row["note"]] if row["note"] else []
    if changed:
        out.append(reason(row))
    return "; ".join(out + list(extra))


def classes_table(rows):
    out = [
        "| Call | Intended decision | Changed, 3 classes | Changed, 10 classes | Inputs certain of their class "
        "| Asks for the probabilities | Verdict | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if "error" in row:
            out.append(f"| {code(row['call'])} | {row['rule']} | | | | | not checked | {row['error']} |")
            continue
        a, b = row[3], row[10]
        if any(row.get("flips at", ())):
            at = ["no ratio" if r is None else f"{r:.4g}" for r in row["flips at"]]
            certain = f"flip once the weight ratio passes {at[0]} (3 classes) and {at[1]} (10 classes)"
        elif a.certain_flips or b.certain_flips:
            certain = "flip"
        else:
            certain = "keep their class"
        extra = []
        if "against the most probable class" in row:
            plain = row["against the most probable class"]
            if not any(plain):
                extra.append("the decision stays the most probable class, as without the weights")
            else:
                extra.append(
                    f"against the most probable class the decision changes at {100 * plain[0]:.1f}% (3 classes) "
                    f"and {100 * plain[1]:.1f}% (10 classes) of the label distributions"
                )
        for K, report in ((3, a), (10, b)):
            if report.two_minima:
                extra.append(f"{report.two_minima} of the {K}-class label distributions have two best answers")
            if report.ties:
                extra.append(f"{report.ties} of the {K}-class label distributions end in a tie")
        changed = verdict(row) != "keeps"
        out.append(
            f"| {code(row['call'])} | {row['rule']} | {100 * a.changed:.1f}% | {100 * b.changed:.1f}% | {certain} "
            f"| {'yes' if a.asks_for_probabilities and b.asks_for_probabilities else 'no'} "
            f"| {'**changes**' if changed else 'keeps'} | {remarks(row, changed, extra)} |"
        )
    return out


def logit_table(rows):
    out = ["| Call | Intended threshold | Measured threshold | Verdict | Note |", "|---|---|---|---|---|"]
    for row in rows:
        if "error" in row:
            out.append(f"| {code(row['call'])} | | | not checked | {row['error']} |")
            continue
        report = row["report"]
        if report.verdict == "always positive":
            measured = f"none: asks for probability {report.asked_when_absent:.2f} where the label is certainly absent"
        elif report.verdict == "never positive":
            measured = (
                f"none: asks for probability {report.asked_when_present:.2f} where the label is certainly present"
            )
        else:
            measured = f"{report.threshold:.4f}"
        changed = report.verdict != "keeps"
        extra = [] if report.monotone else ["the probability asked for is not monotone in the label probability"]
        out.append(
            f"| {code(row['call'])} | {report.intended:.4f} | {measured} "
            f"| {f'**{report.verdict}**' if changed else 'keeps'} | {remarks(row, changed, extra)} |"
        )
    return out


def single_precision(rows):
    """A sentence on the rows that were checked in single precision."""
    single = [row for row in rows if "error" not in row and row[3].precision == "single"]
    if not single:
        return []
    if len(single) == len(rows):
        return ["", "All of these calls compute in single precision inside and were checked in single precision."]
    listed = ", ".join(dict.fromkeys(code(row["call"]) for row in single))
    return ["", f"Checked in single precision, because the call computes in single precision inside: {listed}."]


def page(seconds):
    library_rows = [row for row in ROWS if row["note"] != FIX]
    fix_rows = [row for row in ROWS if row["note"] == FIX]
    checked = [row for row in library_rows if "error" not in row]
    changing = [row for row in checked if verdict(row) != "keeps"]
    libraries = list(dict.fromkeys(row["library"] for row in ROWS))
    several = [row for row in ROWS if row["kind"] == "classes" and "error" not in row]
    versions = ", ".join(version(*LIBRARIES[name][1]) for name in libraries)
    out = [
        "# What common classification losses ask for",
        "",
        "At every input a classification loss has a best possible answer: the one that makes the expected loss",
        f"smallest.  This page works that answer out for {len(library_rows)} calls of classification losses from "
        f"{len(libraries)} libraries,",
        "and compares the decision it leads to with the decision the call is meant to make.",
        "",
        "The page is written by [`audit.py`](audit.py), which gives every call to `lossaudit.check` and",
        "`lossaudit.flip_ratio`, or to `lossaudit.check_binary`.  Nothing on it is typed by hand: to change it, change",
        "the script and run it again.",
        "",
        f"Versions: lossaudit {lossaudit.__version__}, {versions}.  The run took under {math.ceil(seconds / 60)} "
        "minutes on one CPU core.",
        "",
        "## Summary",
        "",
        f"Of the {len(checked)} library calls, **{len(checked) - len(changing)} keep the intended decision** and "
        f"**{len(changing)} change it**.",
    ]
    if changing:
        out += ["", "| Why the decision changes | Calls | Libraries |", "|---|---|---|"]
        for why in REASONS:
            group = [row for row in changing if reason(row) == why]
            if group:
                out.append(f"| {why} | {len(group)} | {', '.join(dict.fromkeys(row['library'] for row in group))} |")
        shown = []
        for why in REASONS:
            if why in EXPLAINED and EXPLAINED[why] not in shown and any(reason(row) == why for row in changing):
                shown.append(EXPLAINED[why])
                out += ["", EXPLAINED[why]]
    if fix_rows:
        kept = sum(verdict(row) == "keeps" for row in fix_rows)
        out += [
            "",
            f"The {len(fix_rows)} rows marked *{FIX}* are not counted above.  "
            f"{'All of them' if kept == len(fix_rows) else f'{kept} of them'} keep the decision.",
        ]
    failed = [row for row in library_rows if "error" in row]
    if failed:
        out += ["", f"{len(failed)} calls could not be checked with the installed versions; their rows say why."]
    if MISSING:
        out += ["", "Not installed, and so left out: " + ", ".join(MISSING) + "."]
    tested = {K: sorted({row[K].tested for row in several}) for K in (3, 10)}
    drawn = " and ".join(
        f"{tested[K][0]}" + (f" to {tested[K][-1]}" if len(tested[K]) > 1 else "") + f" at {K} classes" for K in (3, 10)
    )
    out += [
        "",
        "## How to read the tables",
        "",
        "**Several classes.**  `z` are the scores of a batch, `y` its class indices, `t` targets given as",
        "probabilities and `w` class weights.  Each call is checked at 3 and at 10 classes, on random label",
        f"distributions ({drawn}) and on the inputs that are certain of their class.  All smoothing is {EPS:g}.",
        "",
        "* *Intended decision*: the most probable class.  For a call that takes class weights it is the class with",
        "  the largest `w[k] * p[k]`, which is what cross-entropy with class weights asks for.  The weights rise",
        "  evenly on a log scale from 1 to 10.",
        "* *Changed*: the share of the label distributions at which the loss asks for another class than intended.",
        "* *Inputs certain of their class*: whether an input that is certainly one class is given that class.  For",
        "  a call with class weights, the weights (1, ..., 1, r) are also tried, up to r = 10,000,000; the column",
        "  gives the smallest r at which an input that is certainly a light class is given the heavy one.",
        "* *Asks for the probabilities*: whether the best answer is the label distribution itself (with class",
        "  weights: `w[k] * p[k]`, normalised), so that the outputs of the model can be read as probabilities.  A",
        "  loss can keep the decision without that, as label smoothing does.  The distance allowed is 0.0001, and",
        "  0.001 for a call that computes in single precision inside.",
        "* *Verdict*: `keeps` when no decision changed at 3 or at 10 classes and every input that is certain of",
        "  its class keeps it; `changes` otherwise.",
        "",
        "**One logit.**  `z` is the logit of one label, `y` is 0 or 1, and `t` a target given as a probability.  The",
        'answer of the loss is "present" where its best logit is positive.',
        "",
        '* *Intended threshold*: the label probability above which the answer should be "present".  It is 1/2; or',
        "  `1 / (1 + pos_weight)` for a call with a `pos_weight`; or `1 - alpha` for a call with an `alpha` that",
        "  weights present labels `alpha` and absent labels `1 - alpha`.",
        "* *Measured threshold*: the label probability at which the best logit of the loss turns positive.",
        "* *Verdict*: `keeps` when the two agree to 0.002 and `shifted` when they do not; `always positive` when",
        "  the best logit is positive even where the label is certainly absent.",
    ]
    for name in libraries:
        rows = [row for row in ROWS if row["library"] == name]
        about = f"  {ABOUT[name]}" if name in ABOUT else ""
        out += ["", f"## {name}", "", f"Installed: {version(*LIBRARIES[name][1])}.{about}"]
        for title, kind, table in (("Several classes", "classes", classes_table), ("One logit", "logit", logit_table)):
            of_kind = [row for row in rows if row["kind"] == kind]
            if of_kind:
                out += ["", f"**{title}**", ""] + table(of_kind)
                if kind == "classes":
                    out += single_precision(of_kind)
    out += ["", "## Not covered", "", NOT_COVERED.rstrip()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    chosen = sys.argv[1:]
    unknown = [name for name in chosen if name not in LIBRARIES]
    if unknown:
        sys.exit(f"unknown: {', '.join(unknown)}; the libraries are {', '.join(LIBRARIES)}")
    started = time.perf_counter()
    for name, (rows_of, _) in LIBRARIES.items():
        if chosen and name not in chosen:
            continue
        try:
            rows_of()
        except ImportError as err:
            MISSING.append(name)
            print(f"{name} left out ({err})", flush=True)
    seconds = time.perf_counter() - started
    if chosen:
        print("\n" + page(seconds))
    else:
        target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(page(seconds))
        kept = sum(verdict(row) == "keeps" for row in ROWS)
        print(f"\n{len(ROWS)} rows in {seconds / 60:.1f} minutes, {kept} keep the decision.  Written to {target}")

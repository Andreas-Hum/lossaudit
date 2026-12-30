"""python -m lossaudit : a short tour, computed on the spot."""

import torch
import torch.nn.functional as F

from . import __version__, check, check_binary, fixes, flip_ratio


def main() -> None:
    ce, bce = F.cross_entropy, F.binary_cross_entropy_with_logits
    w = torch.tensor([1.0, 1.0, 30.0], dtype=torch.float64)
    print(f"lossaudit {__version__}, torch {torch.__version__}\n")
    print("Three classes. The last one is rare and carries weight 30: w = [1, 1, 30], smoothing 0.1.")
    cases = [
        ("cross_entropy", None, lambda z, y: ce(z, y, reduction="none")),
        ("cross_entropy(label_smoothing=0.1)", None, lambda z, y: ce(z, y, label_smoothing=0.1, reduction="none")),
        ("cross_entropy(weight=w)", w, lambda z, y: ce(z, y, weight=w, reduction="none")),
        (
            "cross_entropy(weight=w, label_smoothing=0.1)",
            w,
            lambda z, y: ce(z, y, weight=w, label_smoothing=0.1, reduction="none"),
        ),
        (
            "lossaudit.fixes.cross_entropy(weight=w, label_smoothing=0.1)",
            w,
            lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=0.1, reduction="none"),
        ),
    ]
    for name, weights, loss in cases:
        print(f"  {name:<61} {check(loss, 3, class_weights=weights).summary}")
    ratio = flip_ratio(lambda v: lambda z, y: ce(z, y, weight=v, label_smoothing=0.1, reduction="none"), 3)
    print(
        f"\n  cross_entropy(weight, label_smoothing=0.1) starts deciding certain inputs wrongly at weight ratio "
        f"{ratio:.1f}"
    )

    r = torch.tensor(20.0, dtype=torch.float64)
    print("\nOne logit (binary or multi-label). The label is rare and carries pos_weight = 20, smoothing 0.1.")
    binary_cases = [
        ("binary_cross_entropy_with_logits(pos_weight=20)", lambda z, y: bce(z, y, pos_weight=r, reduction="none")),
        ("... with targets smoothed towards 1/2", lambda z, y: bce(z, 0.9 * y + 0.05, pos_weight=r, reduction="none")),
        (
            "lossaudit.fixes.binary_cross_entropy_with_logits(...)",
            lambda z, y: fixes.binary_cross_entropy_with_logits(
                z, y, pos_weight=r, label_smoothing=0.1, reduction="none"
            ),
        ),
    ]
    for name, loss in binary_cases:
        print(f"  {name:<61} {check_binary(loss, pos_weight=20).summary}")


if __name__ == "__main__":
    main()

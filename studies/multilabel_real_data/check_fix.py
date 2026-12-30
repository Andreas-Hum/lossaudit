"""Checks, on random numbers, that the losses of the study are the ones the README names.

    python3 check_fix.py

Arm C of train.py (pos_weight r on targets smoothed towards 1 / (1 + r)) is
lossaudit.fixes.binary_cross_entropy_with_logits(pos_weight=r, label_smoothing=0.1), and arm B is timm's call.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from lossaudit import fixes  # noqa: E402

import train  # noqa: E402

torch.manual_seed(0)
labels = 9
r = torch.exp(torch.empty(labels).uniform_(0.0, 6.5))            # pos_weight from 1 to about 660
z = 3 * torch.randn(512, labels)
y = (torch.rand(512, labels) < 0.1).float()

arm_c = train.make_loss("C", r)(z, y)
package = fixes.binary_cross_entropy_with_logits(z, y, pos_weight=r, label_smoothing=0.1)
module = fixes.BCEWithLogitsLoss(pos_weight=r, label_smoothing=0.1)(z, y)
assert abs(float(arm_c) - float(package)) <= 1e-6 * abs(float(package)), (float(arm_c), float(package))
assert abs(float(arm_c) - float(module)) <= 1e-6 * abs(float(module)), (float(arm_c), float(module))
print(f"arm C equals lossaudit.fixes (function and module): {float(arm_c):.6f} and {float(package):.6f}")

arm_a = train.make_loss("A", r)(z, y)
plain = fixes.binary_cross_entropy_with_logits(z, y, pos_weight=r, label_smoothing=0.0)
assert abs(float(arm_a) - float(plain)) <= 1e-6 * abs(float(plain))
print(f"arm A equals lossaudit.fixes without smoothing: {float(arm_a):.6f} and {float(plain):.6f}")

for arm, eps in (("B", 0.1), ("B2", 0.02)):
    lib = train.make_loss(arm, r)(z, y)                           # timm's own call; train.py asserts its written form
    written = torch.nn.BCEWithLogitsLoss(pos_weight=r)(z, (1 - eps) * y + eps / 2)
    assert abs(float(lib) - float(written)) <= 1e-5 * abs(float(written)), (float(lib), float(written))
    print(f"arm {arm} (timm, smoothing {eps}) equals pos_weight on targets smoothed towards 1/2: "
          f"{float(lib):.6f} and {float(written):.6f}")
print("all checks passed")

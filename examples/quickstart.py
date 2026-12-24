"""The example from the README."""
import torch
import torch.nn.functional as F

import losslens

w = torch.tensor([1.0, 1.0, 30.0])     # the third class is rare, so it carries a large weight

library = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
print(losslens.check(library, num_classes=3, class_weights=w))
print()

fixed = losslens.fixes.CrossEntropyLoss(weight=w, label_smoothing=0.1)
print(losslens.check(fixed, num_classes=3, class_weights=w))
print()

# what each loss asks for at an input that is class 0 with probability 0.95
p = torch.tensor([0.95, 0.03, 0.02])
print("asked for at p = [0.95, 0.03, 0.02]")
print("  library:", [round(float(v), 3) for v in losslens.ask(library, p)])
print("  fixed:  ", [round(float(v), 3) for v in losslens.ask(fixed, p)])
print()

# one logit: a rare label with pos_weight 20, targets smoothed towards 1/2
r = torch.tensor(20.0)
uniform = lambda z, y: F.binary_cross_entropy_with_logits(z, 0.9 * y + 0.05, pos_weight=r, reduction="none")
print(losslens.check_binary(uniform, pos_weight=20))

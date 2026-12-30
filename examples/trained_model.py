"""Does it show in a trained model?  A demonstration on synthetic multi-label data (a few seconds on a CPU).

Six labels with base rates 30%, 10%, 4%, 3%, 2% and 1%.  A small network is trained three times with
pos_weight = negatives / positives, as rare labels are commonly weighted:
    (a) no smoothing,
    (b) targets smoothed towards 1/2 with smoothing 0.1 (what a multi-label BCE with `smoothing` and `pos_weight`
        computes),
    (c) lossaudit.fixes.binary_cross_entropy_with_logits: smoothing towards 1 / (1 + pos_weight).

Expectations from the loss minimum, written before the first run:
    1. Under (b) each of the four labels rarer than 5% is predicted present on more than 95% of the test inputs
       (100% at the loss minimum), so its precision is close to its base rate.
    2. Under (a) and (c) those rates are far lower, and (a) and (c) agree within a few points for every label.
    3. The ranking of inputs is not affected: the area under the ROC curve differs by less than 0.02 between the
       three for every label.  The damage is to the decision at the threshold, not to the ranking.
"""

import torch
import torch.nn.functional as F

from lossaudit import fixes

torch.manual_seed(0)
RATES = [0.30, 0.10, 0.04, 0.03, 0.02, 0.01]
N, D, EPS = 20000, 20, 0.1


def make_data(n, directions, offsets):
    x = torch.randn(n, D)
    return x, torch.bernoulli(torch.sigmoid(2.0 * x @ directions.T + offsets))


directions = F.normalize(torch.randn(len(RATES), D), dim=1)
offsets = torch.zeros(len(RATES))
probe = torch.randn(200000, D) @ directions.T
for j, rate in enumerate(RATES):  # choose each offset so that the label has its base rate
    lo, hi = -20.0, 20.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if torch.sigmoid(2.0 * probe[:, j] + mid).mean() < rate else (lo, mid)
    offsets[j] = (lo + hi) / 2
x_train, y_train = make_data(N, directions, offsets)
x_test, y_test = make_data(N, directions, offsets)
pos_weight = (1 - y_train.mean(0)) / y_train.mean(0)

LOSSES = {
    "(a) pos_weight, no smoothing": lambda z, y: F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight),
    "(b) pos_weight, smoothing towards 1/2": lambda z, y: F.binary_cross_entropy_with_logits(
        z, (1 - EPS) * y + EPS / 2, pos_weight=pos_weight
    ),
    "(c) pos_weight, smoothing towards 1/(1 + pos_weight)": lambda z, y: fixes.binary_cross_entropy_with_logits(
        z, y, pos_weight=pos_weight, label_smoothing=EPS
    ),
}


def auc(score, label):
    rank = torch.empty_like(score)
    rank[score.argsort()] = torch.arange(1, len(score) + 1, dtype=score.dtype)
    n_pos = label.sum()
    return float((rank[label > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(label) - n_pos)))


print("pos_weight per label: " + ", ".join(f"{float(r):.1f}" for r in pos_weight))
for name, loss in LOSSES.items():
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(D, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(RATES)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(30):
        for idx in torch.randperm(N).split(256):
            opt.zero_grad()
            loss(model(x_train[idx]), y_train[idx]).backward()
            opt.step()
    with torch.no_grad():
        z = model(x_test)
    pred = (z > 0).float()
    print(f"\n{name}")
    print("  base rate   predicted present   precision   recall   AUC")
    for j, rate in enumerate(RATES):
        hit = (pred[:, j] * y_test[:, j]).sum()
        print(
            f"  {100 * rate:7.0f}%   {100 * float(pred[:, j].mean()):16.1f}%   "
            f"{float(hit / pred[:, j].sum().clamp(min=1)):9.3f}   {float(hit / y_test[:, j].sum()):6.3f}   "
            f"{auc(z[:, j], y_test[:, j]):.3f}"
        )

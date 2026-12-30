"""The training demonstration of trained_model.py with timm's own loss, self-contained (needs torch and timm only).

Same data, model and seeds.  (a) and (b) are timm's multi-label BCE with pos_weight, without and with smoothing 0.1;
(c) is the same loss without smoothing on targets smoothed towards 1 / (1 + pos_weight).
Expectation, written before the first run: the same picture as trained_model.py.
"""

import torch
import torch.nn.functional as F
from timm.loss import create_classification_loss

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
pos_weight = (1 - y_train.mean(0)) / y_train.mean(0)  # what `--loss-pos-weight neg_pos` computes

plain = create_classification_loss("bce", multi_label=True, smoothing=0.0, pos_weight=pos_weight)
smooth = create_classification_loss("bce", multi_label=True, smoothing=EPS, pos_weight=pos_weight)
LOSSES = {
    "(a) smoothing=0": plain,
    "(b) smoothing=0.1": smooth,
    "(c) smoothing=0, targets smoothed towards 1/(1 + pos_weight)": lambda z, y: plain(
        z, (1 - EPS) * y + EPS / (1 + pos_weight)
    ),
}


def auc(score, label):
    rank = torch.empty_like(score)
    rank[score.argsort()] = torch.arange(1, len(score) + 1, dtype=score.dtype)
    n_pos = label.sum()
    return float((rank[label > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(label) - n_pos)))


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

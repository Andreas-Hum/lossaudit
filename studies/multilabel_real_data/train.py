"""One run of L-218: train one network with one loss, evaluate once at the decision threshold 0.5.

    python3 train.py --root DATA --data goemotions --arm B --seed 0 --split test --out runs

Arms (r = negatives / positives of each label in the training split, what timm calls `neg_pos`):
    A   pos_weight r, no smoothing                         torch.nn.BCEWithLogitsLoss(pos_weight=r)
    B   pos_weight r, targets smoothed towards 1/2, 0.1    timm's multi-label BCE with smoothing=0.1
    B2  as B with smoothing 0.02
    C   pos_weight r, targets smoothed towards 1/(1 + r)   the fix, smoothing 0.1
    D   no pos_weight, targets smoothed towards 1/2, 0.1   smoothing alone
The evaluated split is `val` in the pilot and `test` in the registered runs.  The model after the last epoch is
evaluated; nothing is selected on any split.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.stats import rankdata

import data as D

EPOCHS = {"goemotions": 12, "chest": 8}
BATCH = 128
LR = 1e-3


class TextNet(torch.nn.Module):
    """Mean of word and word-pair embeddings, one hidden layer."""

    def __init__(self, vocab, labels):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(vocab, 128, mode="mean")
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(128, 256), torch.nn.ReLU(),
                                        torch.nn.Linear(256, labels))

    def forward(self, batch):
        ids, offsets = batch
        return self.head(self.emb(ids, offsets))


class ImageNet(torch.nn.Module):
    """Four 3 x 3 convolutions with batch norm, global average pooling, one linear layer."""

    def __init__(self, labels):
        super().__init__()
        layers, c_in = [], 1
        for i, c_out in enumerate((32, 64, 128, 256)):
            layers += [torch.nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), torch.nn.BatchNorm2d(c_out),
                       torch.nn.ReLU()]
            if i < 3:
                layers.append(torch.nn.MaxPool2d(2))
            c_in = c_out
        self.features = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(256, labels)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def make_loss(arm, r):
    bce_w = torch.nn.BCEWithLogitsLoss(pos_weight=r)
    if arm == "A":
        return bce_w
    if arm in ("B", "B2"):
        from timm.loss import create_classification_loss
        eps = 0.1 if arm == "B" else 0.02
        lib = create_classification_loss("bce", multi_label=True, smoothing=eps, pos_weight=r)
        z = torch.randn(64, len(r), generator=torch.Generator().manual_seed(1))
        y = (torch.rand(64, len(r), generator=torch.Generator().manual_seed(2)) < 0.2).float()
        ours = bce_w(z, (1 - eps) * y + eps / 2)          # what the library's call is, written out
        assert abs(float(lib(z, y)) - float(ours)) < 1e-5 * (1 + abs(float(ours))), (float(lib(z, y)), float(ours))
        return lib
    if arm == "C":
        return lambda z, y: bce_w(z, 0.9 * y + 0.1 / (1 + r))
    if arm == "D":
        bce = torch.nn.BCEWithLogitsLoss()
        return lambda z, y: bce(z, 0.9 * y + 0.05)
    raise ValueError(arm)


def batches_text(ids, order):
    for start in range(0, len(order), BATCH):
        chunk = [ids[i] for i in order[start:start + BATCH]]
        offsets = np.cumsum([0] + [len(c) for c in chunk[:-1]])
        yield torch.from_numpy(np.concatenate(chunk)), torch.from_numpy(offsets)


def auc(score, label):
    n_pos = label.sum()
    rank = rankdata(score)
    return float((rank[label > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(label) - n_pos)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", required=True, choices=("goemotions", "chest"))
    ap.add_argument("--arm", required=True, choices=("A", "B", "B2", "C", "D"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", required=True, choices=("val", "test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--speed", action="store_true", help="time one epoch on random numbers of the data's shape")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.data}_{args.arm}_s{args.seed}_{args.split}"
    path = os.path.join(args.out, name + ".json")
    if os.path.exists(path) and not args.speed:
        raise SystemExit(f"{path} exists")
    D.check_files(args.root)
    dat = D.load_goemotions(args.root) if args.data == "goemotions" else D.load_chest(args.root)
    x_train, y_train = dat["train"]
    x_eval, y_eval = dat[args.split]
    if args.speed:                     # no model is trained on the data: inputs and labels are replaced by noise
        rng = np.random.default_rng(0)
        y_train = (rng.random(y_train.shape) < y_train.mean(0)).astype(np.float32)
        if args.data == "chest":
            x_train = rng.standard_normal(x_train.shape, dtype=np.float32)
        else:
            x_train = [rng.integers(1, dat["vocab_size"], size=len(t)) for t in x_train]
    pos, r, group = D.label_table(dat["train"][1])
    r_t = torch.tensor(r, dtype=torch.float32)
    epochs = args.epochs or EPOCHS[args.data]
    torch.manual_seed(args.seed)
    model = TextNet(dat["vocab_size"], y_train.shape[1]) if args.data == "goemotions" else ImageNet(y_train.shape[1])
    loss_fn = make_loss(args.arm, r_t)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    steps = epochs * ((len(y_train) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y_t = torch.from_numpy(y_train)
    x_t = torch.from_numpy(x_train) if args.data == "chest" else None
    gen = torch.Generator().manual_seed(args.seed)
    log, t0 = [], time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_train), generator=gen).numpy()
        total, count = 0.0, 0
        if args.data == "chest":
            feed = ((x_t[order[s:s + BATCH]], order[s:s + BATCH]) for s in range(0, len(order), BATCH))
        else:
            feed = ((b, order[s:s + BATCH]) for b, s in zip(batches_text(x_train, order),
                                                             range(0, len(order), BATCH)))
        for xb, idx in feed:
            opt.zero_grad()
            loss = loss_fn(model(xb), y_t[idx])
            loss.backward()
            opt.step()
            sched.step()
            total, count = total + loss.item() * len(idx), count + len(idx)
        log.append(round(total / count, 5))
        print(f"{name} epoch {epoch + 1}/{epochs} loss {log[-1]} {time.time() - t0:.0f}s", flush=True)
        if args.speed:
            return
    model.eval()
    with torch.no_grad():
        if args.data == "chest":
            z = torch.cat([model(torch.from_numpy(x_eval[s:s + 1000])) for s in range(0, len(x_eval), 1000)])
        else:
            z = torch.cat([model(b) for b in batches_text(x_eval, np.arange(len(x_eval)))])
    z = z.numpy().astype(np.float64)
    rows = []
    for j, label in enumerate(dat["names"]):
        y, pred = y_eval[:, j], (z[:, j] > 0)
        n_pos = int(y.sum())
        tp = int((pred & (y > 0)).sum())
        row = {"label": label, "pos_weight": float(r[j]), "group": group[j], "train_pos": int(pos[j]),
               "n": int(len(y)), "pos": n_pos, "pred_pos": int(pred.sum()), "tp": tp}
        if n_pos >= D.MIN_POS:
            row["auc"] = auc(z[:, j], y)
        rows.append(row)
    np.save(os.path.join(args.out, name + "_logits.npy"), z.astype(np.float32))
    with open(path, "w") as f:
        json.dump({"data": args.data, "arm": args.arm, "seed": args.seed, "split": args.split, "epochs": epochs,
                   "train_loss": log, "seconds": round(time.time() - t0, 1), "labels": rows}, f, indent=1)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()

"""Data for L-218: two public multi-label data sets, read from a folder outside the repository.

GoEmotions (Demszky et al., 2020): train.tsv, dev.tsv, test.tsv, emotions.txt from the authors' repository
(google-research, folder goemotions/data).  ChestMNIST (MedMNIST v2, Yang et al., 2023; images of the NIH
ChestX-ray14 set at 28 x 28): chestmnist.npz from Zenodo record 10519652.  `python3 data.py DIR` checks the files
against the hashes below and prints the label table that the registration uses.
"""
import collections
import hashlib
import os
import re
import sys

import numpy as np

SHA256 = {
    "goemotions/train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "goemotions/dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "goemotions/test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    "goemotions/emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
    "chest/chestmnist.npz": "12c11b8956805ea3151f0ce7b4e64e634d4f5fce87fe72b7e084ebe5a48d33df",
}
CHEST_NAMES = ["atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule", "pneumonia",
               "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural_thickening", "hernia"]
EPS_CRIT = {0.1: 19.0, 0.02: 99.0}          # the ratio (2 - eps) / eps from which the law calls a label lost
BAND = 30.0 / 19.0                           # labels within this factor of the critical ratio are "boundary"
MIN_POS = 20                                 # fewer positives in the evaluated split: no AUC, no balanced accuracy


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(root):
    for rel, want in SHA256.items():
        got = sha256(os.path.join(root, rel))
        if got != want:
            raise SystemExit(f"hash of {rel} is {got}, expected {want}")


def _tokens(text):
    words = re.findall(r"[a-z0-9']+|[^\w\s]", text.lower())
    return words + [a + "_" + b for a, b in zip(words, words[1:])]


def _read_tsv(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            assert len(parts) == 3
            texts.append(parts[0])
            labels.append([int(t) for t in parts[1].split(",")])
    return texts, labels


def load_goemotions(root):
    """Returns names and, per split, (token ids as a list of arrays, label matrix).  Vocabulary from train only."""
    folder = os.path.join(root, "goemotions")
    names = [l.strip() for l in open(os.path.join(folder, "emotions.txt"), encoding="utf-8").read().split("\n")
             if l.strip()]
    raw = {s: _read_tsv(os.path.join(folder, s + ".tsv")) for s in ("train", "dev", "test")}
    count = collections.Counter()
    for text in raw["train"][0]:
        count.update(_tokens(text))
    vocab = {}
    for tok, c in sorted(count.items()):
        if c >= (3 if "_" in tok else 2):        # a token with "_" is a pair of neighbouring words
            vocab[tok] = len(vocab) + 1          # 0 is the padding / unknown bucket
    out = {"names": names, "vocab_size": len(vocab) + 1}
    for split, key in (("train", "train"), ("dev", "val"), ("test", "test")):
        texts, labels = raw[split]
        ids = [np.array([vocab[t] for t in _tokens(text) if t in vocab] or [0], dtype=np.int64) for text in texts]
        y = np.zeros((len(texts), len(names)), dtype=np.float32)
        for i, ls in enumerate(labels):
            y[i, ls] = 1.0
        out[key] = (ids, y)
    return out


def load_chest(root):
    d = np.load(os.path.join(root, "chest", "chestmnist.npz"), allow_pickle=False)
    out = {"names": CHEST_NAMES}
    for split in ("train", "val", "test"):
        x = (d[split + "_images"].astype(np.float32) / 255.0 - 0.5) / 0.25
        out[split] = (x[:, None, :, :], d[split + "_labels"].astype(np.float32))
    return out


def label_table(y_train, eps=0.1):
    """Per label: positives, pos_weight r = negatives / positives, and the group that the law assigns at eps.

    H: r >= crit * BAND (lost, clearly).  L: r <= crit / BAND (kept, clearly).  M: in between (boundary)."""
    n = len(y_train)
    pos = y_train.sum(0)
    r = (n - pos) / pos
    crit = EPS_CRIT[eps]
    group = ["H" if ri >= crit * BAND else ("L" if ri <= crit / BAND else "M") for ri in r]
    return pos.astype(int), r, group


if __name__ == "__main__":
    root = sys.argv[1]
    check_files(root)
    for name, data in (("goemotions", load_goemotions(root)), ("chest", load_chest(root))):
        y = data["train"][1]
        pos, r, g1 = label_table(y, 0.1)
        _, _, g2 = label_table(y, 0.02)
        print(f"\n{name}: train {len(y)}, val {len(data['val'][1])}, test {len(data['test'][1])}"
              + (f", vocabulary {data['vocab_size']}" if "vocab_size" in data else ""))
        print("label                train_pos  pos_weight  group(0.1)  group(0.02)  val_pos  test_pos")
        for j in np.argsort(-pos):
            print(f"{data['names'][j]:20s}{pos[j]:9d}  {r[j]:10.2f}  {g1[j]:>9s}  {g2[j]:>10s}  "
                  f"{int(data['val'][1][:, j].sum()):7d}  {int(data['test'][1][:, j].sum()):8d}")

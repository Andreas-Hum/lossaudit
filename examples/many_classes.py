"""What a check costs as the number of classes grows, and what it finds there.

Run:  python examples/many_classes.py        (about five minutes on one CPU core)

The loss is PyTorch's cross-entropy with class weights and label smoothing 0.1, next to the fix from this package.
One class in K carries weight 30.  Up to 20 classes `check` takes Newton steps from two starts; with more it uses a
first-order method from one start, and above 100 classes it draws fewer label distributions.  Every number printed
is computed here, and the script stops if a measured flip ratio is off its closed form.  The seconds are for the
machine that ran it, on one thread.
"""

import time

import torch
import torch.nn.functional as F

import lossaudit
from lossaudit import fixes

EPS = 0.1
torch.set_num_threads(1)


def library(w):
    return lambda z, y: F.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")


def fixed(w):
    return lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")


def timed(loss, K, w):
    start = time.perf_counter()
    report = lossaudit.check(loss, K, class_weights=w)
    return report, time.perf_counter() - start


def cells(report, seconds, ratio):
    flips_at = "never" if ratio is None else f"{ratio:.0f}"
    return f"{100 * report.changed:6.1f}%  {seconds:7.1f}  {flips_at:>8}"


print(f"torch {torch.__version__}, one thread; weights w = (1, ..., 1, 30), label smoothing {EPS}")
print("library loss: cross_entropy(weight=w, label_smoothing=0.1)")
print("the fix:      lossaudit.fixes.cross_entropy(weight=w, label_smoothing=0.1)")
print("tested:       random label distributions with a clear intended class")
print("changed:      share of them that the loss decides differently")
print("seconds:      one call of lossaudit.check")
print("flips at:     smallest weight ratio at which an input that is certainly class 0 is decided as the heavy class")
print("              (lossaudit.flip_ratio; the closed form for the library loss is (K (1 - 0.1) + 0.1) / 0.1)")
print()
print("                         library loss                  the fix")
print("classes  tested  method  changed  seconds  flips at    changed  seconds  flips at")
reports = {}
for K in (3, 10, 20, 50, 100, 300, 1000):
    w = torch.ones(K, dtype=torch.float64)
    w[-1] = 30.0
    (a, seconds_a), (b, seconds_b) = timed(library(w), K, w), timed(fixed(w), K, w)
    ratio_a, ratio_b = lossaudit.flip_ratio(library, K), lossaudit.flip_ratio(fixed, K)
    assert a.tested == b.tested and a.method == b.method
    assert ratio_a is not None and abs(ratio_a * EPS / (K * (1 - EPS) + EPS) - 1) < 1e-4
    reports[K] = a
    row = f"{cells(a, seconds_a, ratio_a)}    {cells(b, seconds_b, ratio_b)}"
    print(f"{K:7d}  {a.tested:6d}  {a.method:<7} {row}", flush=True)

print()
print("The report for the library loss at 1000 classes:")
print()
print(reports[1000])
print()
print("A loss object with float32 weights is checked in single precision, where the search stops at a looser")
print("tolerance.  torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1) with the same weights as float32:")
for K in (100, 1000):
    w = torch.ones(K)
    w[-1] = 30.0
    report, seconds = timed(torch.nn.CrossEntropyLoss(weight=w, label_smoothing=EPS), K, w)
    print(f"{K:7d}  classes: changed {100 * report.changed:.1f}%, {seconds:.1f} seconds", flush=True)

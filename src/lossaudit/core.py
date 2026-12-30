"""What does a classification loss ask a model for?

At an input whose label is class k with probability p[k], the best answer a model can give under a loss is the
score vector z that minimises the expected loss  sum_k p[k] * loss(z, k).  The functions here find that answer
numerically, for any loss written in PyTorch, and compare the decision it makes with the decision you intend.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

__all__ = ["ask", "check", "check_binary", "flip_ratio", "Report", "BinaryReport"]

_HINT = (
    "the loss must return one value per example: call it with reduction='none' "
    "(a mean over the batch hides the per-example loss, and PyTorch's weighted mean also rescales it)"
)


# ----------------------------------------------------------------------------------------------------------------
# Calling the loss
# ----------------------------------------------------------------------------------------------------------------
def _refused(err):
    """Whether `err` is the check's own refusal of a loss that returns a mean, not an error from inside the loss."""
    return isinstance(err, ValueError) and err.args == (_HINT,)


def _unreduced(loss):
    """A loss object that carries a `reduction` setting is copied with reduction='none'."""
    if isinstance(getattr(loss, "reduction", None), str) and loss.reduction != "none":
        loss = copy.copy(loss)
        loss.reduction = "none"
    return loss


def _values(loss, scores, labels):
    out = loss(scores, labels)
    if not torch.is_tensor(out):
        raise TypeError("the loss must return a torch tensor")
    if out.dim() == 0 or out.shape[0] != scores.shape[0]:
        raise ValueError(_HINT)
    if out.dim() > 1:  # one value per class or per pixel: add them up
        out = out.reshape(out.shape[0], -1).sum(1)
    return out.to(scores.dtype)


def _pick_dtype(call):
    """Double precision when the loss accepts float64 scores, single precision otherwise (float32 weights, say)."""
    first: Exception | None = None
    for dtype in (torch.float64, torch.float32):
        try:
            call(dtype)
            return dtype
        except Exception as err:  # a dtype mismatch surfaces as RuntimeError in PyTorch
            if _refused(err):
                raise
            first = first or err
    assert first is not None
    raise first


def _computes_in_double(loss, K):
    """False for a loss that takes float64 scores and computes in single precision inside, as Keras losses do.

    Scores that single precision holds exactly are nudged by less than single precision resolves.  A loss that
    computes in double notices; a loss that rounds its input to single returns the same values bit for bit.
    """
    gen = torch.Generator().manual_seed(0)
    n = 64  # small and large scores, so that a loss with a flat part (a hinge) is met where it is not flat
    size = torch.logspace(-2, 0.5, n, dtype=torch.float32)[:, None]
    scores = (size * torch.randn(n, K, generator=gen, dtype=torch.float32)).double()
    nudge = 1 + 1e-9 * (0.5 + 0.5 * torch.rand(n, K, generator=gen, dtype=torch.float64))
    labels = torch.arange(n) % K
    with torch.no_grad():
        a, b = loss(scores, labels), loss(scores * nudge, labels)
    return a.dtype == torch.float64 and bool((a != b).any())


def _with_one_hot_targets(loss, K):
    """For a loss that takes its targets as rows of zeros and ones: the class indices are turned into such rows."""

    def call(scores, labels):
        return loss(scores, torch.nn.functional.one_hot(labels, K).to(scores.dtype))

    return call


def _rows_of(loss, K):
    """rows(Z)[n, k] is the loss of the scores Z[n] when the label is k."""
    labels = torch.arange(K)

    def rows(Z):
        N = Z.shape[0]
        return _values(loss, Z.repeat_interleave(K, 0), labels.repeat(N)).reshape(N, K)

    return rows


def _table_of(loss, P):
    """table(Z)[n, k] is P[n, k] times the loss of the scores Z[n] when the label is k.

    Summed over k it is the expected loss at input n.  A label with probability zero is not evaluated, so an input
    that is certain of its label costs one loss value instead of K.
    """
    if bool((P != 0).all()):
        rows = _rows_of(loss, P.shape[1])
        return lambda Z: P * rows(Z)
    n, k = torch.nonzero(P, as_tuple=True)
    p = P[n, k]
    return lambda Z: torch.zeros_like(P).index_put((n, k), p * _values(loss, Z[n], k))


# ----------------------------------------------------------------------------------------------------------------
# Minimising the expected loss, every row at once (rows are independent)
# ----------------------------------------------------------------------------------------------------------------
_NEWTON_CLASSES = 20  # 'auto' takes Newton steps up to this many classes: one step costs K times a first-order step
_BLOCK = 4_000_000  # scores handed to the loss at a time by the first-order method


def _newton(table, Z0, iters=250):
    double = Z0.dtype == torch.float64
    tol, lam_min = (1e-10, 1e-10) if double else (2e-5, 1e-5)
    Z = Z0.clone()
    N, K = Z.shape
    lam = torch.full((N, 1, 1), 1e-2, dtype=Z0.dtype)
    eye = torch.eye(K, dtype=Z0.dtype)
    stall = 0
    for _ in range(iters):
        Zr = Z.clone().requires_grad_(True)
        r = table(Zr).sum(1)
        (g,) = torch.autograd.grad(r.sum(), Zr, create_graph=True)
        H = torch.stack([torch.autograd.grad(g[:, j].sum(), Zr, retain_graph=True)[0] for j in range(K)], 2)
        g, r, H = g.detach(), r.detach(), H.detach()
        if g.abs().amax() < tol:
            break
        H = torch.where(torch.isfinite(H), H, torch.zeros_like(H))
        step, info = torch.linalg.solve_ex(H + lam * eye, -g.unsqueeze(2))
        step = step.squeeze(2)
        bad = (info != 0)[:, None] | ~torch.isfinite(step)
        step = torch.where(bad, -g, step)
        nrm = step.norm(dim=1, keepdim=True).clamp(min=1e-30)
        step = step * (nrm.clamp(max=4.0) / nrm)
        Zn = Z + step
        with torch.no_grad():
            rn = table(Zn).sum(1)
        ok = (rn < r) & torch.isfinite(rn)
        Z = torch.where(ok[:, None], Zn, Z)
        lam = torch.where(ok[:, None, None], lam / 4, lam * 6).clamp(lam_min, 1e8)
        stall = 0 if bool(ok.any()) else stall + 1
        if stall >= 8:
            break
    with torch.no_grad():
        r = table(Z).sum(1)
    return Z, r


def _lbfgs(loss, P):
    """First-order method: for losses without second derivatives, and for more classes than Newton steps can serve.

    Above 20 classes the search runs on the scores divided by `scale`, one over the square root of the label
    probability.  At the minimum of a cross-entropy the curvature along a score is proportional to that probability,
    so the scaling saves most of the steps there; it does not move the minimum.  The search is in double precision
    whatever the loss computes in, and the rows go to the loss in blocks, so that memory stays bounded however many
    classes there are.
    """
    N, K = P.shape
    double = P.dtype == torch.float64
    scale = torch.ones(N, K, dtype=torch.float64)
    if K > _NEWTON_CLASSES:
        scale = P.double().clamp(min=0.01 / K).rsqrt()
    U = torch.zeros(N, K, dtype=torch.float64, requires_grad=True)
    step = max(1, _BLOCK // (max(int((P != 0).sum(1).max()), 1) * K))
    blocks = [(slice(a, a + step), _table_of(loss, P[a : a + step])) for a in range(0, N, step)]
    opt = torch.optim.LBFGS(
        [U],
        max_iter=5000,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12 if double else 1e-6,
        tolerance_change=1e-16 if double else 1e-9,
    )

    def closure():
        opt.zero_grad()
        total = torch.zeros((), dtype=torch.float64)
        for rows, table in blocks:
            value = table((U[rows] * scale[rows]).to(P.dtype)).double().sum()
            value.backward()
            total += value.detach()
        return total

    opt.step(closure)
    return (U.detach() * scale).to(P.dtype)


def _minimise(loss, P, method="auto", seed=0):
    """Scores that minimise the expected loss in every row, a flag for rows where two starts disagree, and the
    method that was used.

    'auto' takes Newton steps from two starts up to 20 classes.  With more classes, or when the loss has no second
    derivatives, it uses the first-order method from one start.
    """
    if method not in ("auto", "newton", "lbfgs"):
        raise ValueError("method must be 'auto', 'newton' or 'lbfgs'")
    none = torch.zeros(P.shape[0], dtype=torch.bool)
    if method == "lbfgs" or (method == "auto" and P.shape[1] > _NEWTON_CLASSES):
        return _lbfgs(loss, P), none, "lbfgs"
    table = _table_of(loss, P)
    try:
        gen = torch.Generator().manual_seed(seed)
        Za, ra = _newton(table, torch.zeros_like(P))
        start = torch.log(P.clamp(min=1e-6)) + 0.3 * torch.randn(P.shape, generator=gen, dtype=P.dtype)
        Zb, rb = _newton(table, start)
    except RuntimeError:
        if method == "newton":
            raise
        return _lbfgs(loss, P), none, "lbfgs"
    rtol = 1e-7 if P.dtype == torch.float64 else 1e-4
    Z = torch.where((rb < ra)[:, None], Zb, Za)
    multi = (Za.argmax(1) != Zb.argmax(1)) & ((ra - rb).abs() > rtol * (1 + ra.abs()))
    return Z, multi, "newton"


def _posteriors(N, K, seed, dtype):
    """Label distributions drawn uniformly from the simplex, kept slightly away from its boundary."""
    gen = torch.Generator().manual_seed(seed)
    E = -torch.log(torch.rand(N, K, generator=gen, dtype=torch.float64).clamp(min=1e-300))
    return (0.98 * E / E.sum(1, keepdim=True) + 0.02 / K).to(dtype)


_TARGETS = {"indices": "class indices", "one_hot": "one-hot targets"}


def _setup(loss, K, targets="indices"):
    if targets not in _TARGETS:
        raise ValueError("targets must be 'indices' or 'one_hot'")
    plain = _unreduced(loss)
    forms = {"indices": plain, "one_hot": _with_one_hot_targets(plain, K)}
    loss = forms[targets]

    def probe(dtype, loss=loss):
        # one row more than there are classes, so that targets of the wrong shape cannot pass by broadcasting
        return _values(loss, torch.zeros(K + 1, K, dtype=dtype), torch.arange(K + 1) % K)

    try:
        dtype = _pick_dtype(probe)
    except Exception as err:
        if _refused(err):
            raise
        other = "one_hot" if targets == "indices" else "indices"
        try:
            _pick_dtype(lambda dtype: probe(dtype, forms[other]))
        except Exception:
            raise err from None
        raise ValueError(
            f"the loss fails on {_TARGETS[targets]} and runs on {_TARGETS[other]}: pass targets='{other}'"
        ) from err
    if dtype == torch.float64 and not _computes_in_double(loss, K):
        try:
            probe(torch.float32)
            dtype = torch.float32
        except Exception:  # the loss takes float64 scores only
            pass
    return loss, dtype


# ----------------------------------------------------------------------------------------------------------------
# Public: several classes
# ----------------------------------------------------------------------------------------------------------------
def ask(
    loss: Callable, probs, link: str | None = "softmax", method: str = "auto", targets: str = "indices"
) -> torch.Tensor:
    """The answer the loss asks for at given label probabilities.

    loss     loss(scores [M, K], class indices [M]) -> one value per example [M]
    probs    [N, K] (or [K]): each row holds the probabilities of the K labels at one input
    link     'softmax' (default) or 'sigmoid' to turn the best scores into probabilities, None for the scores
    method   'newton': Newton steps from two starts.  'lbfgs': a first-order method from one start.  'auto'
             (default) takes Newton steps up to 20 classes and the first-order method with more classes, or when
             the loss has no second derivatives.
    targets  'indices' (default), or 'one_hot' for a loss that takes its targets as rows of zeros and ones [M, K],
             as losses for soft targets do

    Returns a tensor shaped like `probs`.  A loss that asks for the probabilities themselves returns `probs`.
    """
    P = torch.as_tensor(probs)
    single = P.dim() == 1
    P = P.reshape(-1, P.shape[-1])
    loss, dtype = _setup(loss, P.shape[1], targets)
    Z, _, _ = _minimise(loss, P.to(dtype), method)
    if link == "softmax":
        Z = torch.softmax(Z, 1)
    elif link == "sigmoid":
        Z = torch.sigmoid(Z)
    elif link not in (None, "none"):
        raise ValueError("link must be 'softmax', 'sigmoid' or None")
    return Z[0] if single else Z


@dataclass
class Report:
    """Result of `check`.  `keeps_decision` is the verdict; `print(report)` gives the details.

    num_classes     K
    class_weights   the weights of the intended decision, or None for the most probable class
    changed         share of the tested label distributions at which the loss decides differently
    tested          number of label distributions with a clear intended class
    worst           clearest case that the loss overturns: its p, the intended class and the chosen class
    certain_flips   pairs (class, class chosen for an input that is certainly that class)
    ties            tested distributions at which the best scores tie at the top
    two_minima      distributions at which two starts found different decisions (the loss is not convex); only
                    the 'newton' method looks for them
    gap             largest distance between the answer asked for and the reference probabilities;
                    `asks_for_probabilities` says whether it is zero as far as the precision shows
    precision       'double', or 'single' for a loss that does not accept float64 scores or that computes in
                    single precision inside
    method          'newton' or 'lbfgs': how the loss was minimised at the random label distributions
    """

    num_classes: int
    class_weights: list[float] | None
    changed: float
    tested: int
    worst: dict | None
    certain_flips: list[tuple[int, int]]
    ties: int
    two_minima: int
    gap: float
    precision: str
    method: str = "newton"

    @property
    def keeps_decision(self) -> bool:
        return self.changed == 0 and not self.certain_flips

    @property
    def asks_for_probabilities(self) -> bool:
        """Whether the loss asks for the probabilities themselves (with class weights: for the weighted
        probabilities), as far as the precision of the check shows."""
        return self.gap < (1e-4 if self.precision == "double" else 1e-3)

    @property
    def summary(self) -> str:
        if self.keeps_decision:
            return "keeps the decision"
        parts = []
        if self.changed:
            parts.append(f"changes the decision at {100 * self.changed:.1f}% of label distributions")
        if self.certain_flips:
            flips = ", ".join(f"{a} -> {b}" for a, b in self.certain_flips[:4])
            more = ", ..." if len(self.certain_flips) > 4 else ""
            parts.append(f"decides certain inputs wrongly (class {flips}{more})")
        return "; ".join(parts)

    def __str__(self) -> str:
        rule = "the most probable class" if self.class_weights is None else "the largest weight x probability"
        out = [f"lossaudit: {self.num_classes} classes, intended decision = {rule}"]
        if self.class_weights is not None:
            out.append("  weights " + _fmt(self.class_weights))
        out.append(
            f"  decision changed at {100 * self.changed:.1f}% of {self.tested} random label distributions "
            f"with a clear intended class"
        )
        if self.worst and self.num_classes <= 10:
            out.append(
                f"    clearest case overturned: p = {_fmt(self.worst['p'])}, intended class "
                f"{self.worst['intended']}, the loss asks for class {self.worst['chosen']}"
            )
        elif self.worst:
            p, i, j = self.worst["p"], self.worst["intended"], self.worst["chosen"]
            out.append(
                f"    clearest case overturned: intended class {i} (probability {p[i]:.3g}), "
                f"the loss asks for class {j} (probability {p[j]:.3g})"
            )
        if self.certain_flips:
            shown = self.certain_flips if len(self.certain_flips) <= 10 else self.certain_flips[:5]
            for a, b in shown:
                out.append(f"  an input that is certainly class {a} is decided as class {b}")
            if len(shown) < len(self.certain_flips):
                out.append(f"  and so are {len(self.certain_flips) - len(shown)} more certain inputs")
        else:
            out.append("  inputs that are certainly one class keep that class")
        ref = "the probabilities" if self.class_weights is None else "the weighted probabilities"
        gap = f"largest gap {self.gap:.3f}" if self.gap >= 0.0005 else f"largest gap {self.gap:.1e}"
        if not self.asks_for_probabilities:
            proper = f"no ({gap})"
        elif self.gap < 1e-4:
            proper = "yes"
        else:  # below what single precision resolves
            proper = f"yes, as far as single precision shows ({gap})"
        out.append(f"  asks for {ref} themselves: {proper}")
        if self.two_minima:
            out.append(f"  {self.two_minima} distributions have two different best answers (the loss is not convex)")
        if self.ties:
            out.append(f"  {self.ties} distributions end in a tie at the top")
        if self.precision == "single":
            out.append("  checked in single precision (the loss does not compute in double precision)")
        if self.method == "lbfgs":
            out.append("  minimised with the first-order method from one start (a second minimum is not looked for)")
        out.append("  verdict: " + ("keeps the decision" if self.keeps_decision else "CHANGES THE DECISION"))
        return "\n".join(out)


def _fmt(values) -> str:
    items = [f"{float(v):.3g}" for v in values]
    if len(items) > 10:
        items = [*items[:3], "...", *items[-3:]]
    return "[" + ", ".join(items) + "]"


def _default_samples(K: int) -> int:
    """600 label distributions, and fewer above 100 classes: one step costs n_samples x K x K scores."""
    return 600 if K <= 100 else max(50, 6_000_000 // (K * K))


def check(
    loss: Callable,
    num_classes: int,
    class_weights: Sequence[float] | torch.Tensor | None = None,
    n_samples: int | None = None,
    seed: int = 0,
    method: str = "auto",
    targets: str = "indices",
) -> Report:
    """Does the loss ask for the decision you intend?

    loss            loss(scores [M, K], class indices [M]) -> one value per example [M].  A loss object with a
                    `reduction` setting (torch.nn losses, for example) is checked with reduction='none'.
    num_classes     K
    class_weights   the weights your decision is meant to carry (a sequence or a tensor): the intended decision is
                    the class with the largest weight x probability.  Leave out for the most probable class.
    n_samples       number of random label distributions: 600 by default, and fewer above 100 classes, because
                    one step evaluates the loss on n_samples x K x K scores
    seed            seed of the random label distributions
    method          'auto' (default), 'newton' or 'lbfgs', as for `ask`
    targets         'indices' (default): the loss takes class indices.  'one_hot': it takes its targets as rows of
                    zeros and ones [M, K], as losses for soft targets do; the label of an example is then given as
                    the row that is one at its class.

    The loss is minimised at `n_samples` random label distributions and at the K certain inputs, and the decision
    of its best answer (the largest score) is compared with the intended one.
    """
    K = int(num_classes)
    if n_samples is None:
        n_samples = _default_samples(K)
    loss, dtype = _setup(loss, K, targets)
    w = torch.ones(K, dtype=dtype) if class_weights is None else torch.as_tensor(class_weights).to(dtype)
    if w.shape != (K,) or bool((w < 0).any()):
        raise ValueError("class_weights must hold one non-negative weight per class")
    P = _posteriors(n_samples, K, seed, dtype)
    Z, multi, how = _minimise(loss, P, method, seed)
    s = P * w
    top = s.topk(2, 1).values
    clear = top[:, 0] > 1.03 * top[:, 1]
    zt = Z.topk(2, 1).values
    tie = (zt[:, 0] - zt[:, 1]) < (1e-6 if dtype == torch.float64 else 1e-4)
    changed = (Z.argmax(1) != s.argmax(1)) & clear & ~tie
    worst = None
    if bool(changed.any()):
        margin = torch.where(changed, top[:, 0] / top[:, 1].clamp(min=1e-300), torch.zeros_like(top[:, 0]))
        i = int(margin.argmax())
        digits = 3 if K <= 10 else 6
        p = [round(float(v), digits) for v in P[i]]
        worst = {"p": p, "intended": int(s[i].argmax()), "chosen": int(Z[i].argmax())}
    Zv, _, _ = _minimise(loss, torch.eye(K, dtype=dtype), method, seed)
    flips = [(k, int(Zv[k].argmax())) for k in range(K) if w[k] > 0 and int(Zv[k].argmax()) != k]
    ref = s / s.sum(1, keepdim=True)
    return Report(
        num_classes=K,
        class_weights=None if class_weights is None else [float(v) for v in w],
        changed=float(changed.sum()) / max(int(clear.sum()), 1),
        tested=int(clear.sum()),
        worst=worst,
        certain_flips=flips,
        ties=int((tie & clear).sum()),
        two_minima=int(multi.sum()),
        gap=float((torch.softmax(Z, 1) - ref).abs().max()),
        precision="double" if dtype == torch.float64 else "single",
        method=how,
    )


def flip_ratio(
    make_loss: Callable, num_classes: int, max_ratio: float = 1e7, method: str = "auto", targets: str = "indices"
) -> float | None:
    """Smallest weight ratio at which an input that is certainly class 0 is decided as the heavy class.

    make_loss   make_loss(weights) -> loss, called with weights (1, ..., 1, ratio) as a float64 tensor
    targets     'indices' (default) or 'one_hot', as for `check`
    Returns None when the decision survives every ratio up to `max_ratio`.
    """
    K = int(num_classes)

    def flipped(ratio):
        w = torch.ones(K, dtype=torch.float64)
        w[K - 1] = ratio
        loss, dtype = _setup(make_loss(w), K, targets)
        certain = torch.zeros(1, K, dtype=dtype)
        certain[0, 0] = 1.0
        Z, _, _ = _minimise(loss, certain, method)
        return int(Z.argmax(1)) == K - 1

    if not flipped(max_ratio):
        return None
    lo, hi = 1.0, float(max_ratio)
    for _ in range(26):
        mid = math.sqrt(lo * hi)
        if flipped(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ----------------------------------------------------------------------------------------------------------------
# Public: one logit (binary and multi-label losses)
# ----------------------------------------------------------------------------------------------------------------
def _finite(values: torch.Tensor) -> torch.Tensor:
    """Infinite and undefined loss values become very large finite ones, so that a minimum can still be taken."""
    return torch.nan_to_num(values, nan=1e30, posinf=1e30, neginf=-1e30)


@dataclass
class BinaryReport:
    """Result of `check_binary`.  `keeps_decision` is the verdict; `print(report)` gives the details.

    threshold           label probability above which the best logit is positive (0: always, 1: never)
    intended            the threshold you meant
    verdict             'keeps', 'shifted', 'always positive' or 'never positive'
    asked_when_absent   probability the loss asks for where the label is certainly absent
    asked_when_present  probability the loss asks for where the label is certainly present
    monotone            whether the probability asked for never falls as the label probability rises
    """

    threshold: float
    intended: float
    verdict: str
    asked_when_absent: float
    asked_when_present: float
    monotone: bool

    @property
    def keeps_decision(self) -> bool:
        return self.verdict == "keeps"

    @property
    def summary(self) -> str:
        if self.verdict == "always positive":
            return (
                f"positive for every input (asks for probability {self.asked_when_absent:.3f} "
                f"where the label is certainly absent)"
            )
        if self.verdict == "never positive":
            return "never positive"
        return f"positive above label probability {self.threshold:.4f} (intended {self.intended:.4f})"

    def __str__(self) -> str:
        out = [f"lossaudit: one logit, intended decision = positive above label probability {self.intended:.4f}"]
        if self.verdict == "always positive":
            out.append("  the best answer is positive for every input, also where the label is certainly absent")
            out.append(f"    (the loss asks for probability {self.asked_when_absent:.3f} there)")
        elif self.verdict == "never positive":
            out.append("  the best answer is never positive, also where the label is certainly present")
            out.append(f"    (the loss asks for probability {self.asked_when_present:.3f} there)")
        else:
            out.append(f"  the best answer turns positive at label probability {self.threshold:.4f}")
        if not self.monotone:
            out.append("  the probability asked for is not monotone in the label probability")
        out.append("  verdict: " + ("keeps the decision" if self.keeps_decision else self.verdict.upper()))
        return "\n".join(out)


def check_binary(loss: Callable, pos_weight: float | None = None, intended: float | None = None) -> BinaryReport:
    """Where does a one-logit loss put its decision threshold?

    loss        loss(logits [M], targets [M] of zeros and ones) -> one value per example [M]
    pos_weight  the weight on positives your decision is meant to carry: the intended rule is "positive when the
                label probability exceeds 1 / (1 + pos_weight)".  Leave out for one half.
    intended    the intended threshold itself, if it is neither of the above

    No derivatives are needed: the expected loss is minimised over a fine grid of logits.
    """
    loss = _unreduced(loss)
    if intended is None:
        intended = 0.5 if pos_weight is None else 1.0 / (1.0 + float(pos_weight))

    def curves(dtype, n=60001):
        z = torch.linspace(-30, 30, n, dtype=dtype)
        with torch.no_grad():
            l1 = _values(loss, z, torch.ones_like(z)).double()
            l0 = _values(loss, z, torch.zeros_like(z)).double()
        return z.double(), _finite(l1), _finite(l0)

    dtype = _pick_dtype(lambda dt: curves(dt, 3))
    z, l1, l0 = curves(dtype)
    grid = torch.linspace(0, 1, 4001, dtype=torch.float64)
    best = torch.cat([z[(c[:, None] * l1[None] + (1 - c[:, None]) * l0[None]).argmin(1)] for c in grid.split(100)])
    positive = best > 0
    slope = None
    try:  # where the expected loss is flat at logit zero: exact when the loss is convex in the logit
        d = []
        for y in (1.0, 0.0):
            z0 = torch.zeros(1, dtype=dtype, requires_grad=True)
            d.append(float(torch.autograd.grad(_values(loss, z0, torch.full((1,), y, dtype=dtype)).sum(), z0)[0]))
        if d[1] != d[0]:
            slope = d[1] / (d[1] - d[0])
    except RuntimeError:
        pass
    if bool(positive.all()):
        threshold, verdict = 0.0, "always positive"
    elif not bool(positive.any()):
        threshold, verdict = 1.0, "never positive"
    else:
        threshold = float(grid[int(positive.double().argmax())])
        if slope is not None and abs(slope - threshold) < 6e-4:
            threshold = slope
        verdict = "keeps" if abs(threshold - intended) < 2e-3 else "shifted"
    asked = torch.sigmoid(best)  # on this scale a loss that is flat to rounding at large logits does not wobble
    return BinaryReport(
        threshold=threshold,
        intended=float(intended),
        verdict=verdict,
        asked_when_absent=float(asked[0]),
        asked_when_present=float(asked[-1]),
        monotone=bool((asked[1:] >= asked[:-1] - 1e-9).all()),
    )

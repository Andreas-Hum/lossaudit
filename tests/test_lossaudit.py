"""Every number here is a closed form, so the checker is tested against mathematics and not against itself."""

import pytest
import torch
import torch.nn.functional as F

import lossaudit
from lossaudit import fixes

EPS = 0.1
ce, bce = F.cross_entropy, F.binary_cross_entropy_with_logits


def norm(m):
    return m / m.sum(-1, keepdim=True)


def grid(K, n=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    return norm(torch.rand(n, K, generator=g, dtype=torch.float64) + 0.02)


def heavy(K, ratio):
    w = torch.ones(K, dtype=torch.float64)
    w[-1] = ratio
    return w


# ---------------------------------------------------------------- several classes
def test_plain_cross_entropy_asks_for_the_probabilities():
    loss = lambda z, y: ce(z, y, reduction="none")
    P = grid(4)
    assert torch.allclose(lossaudit.ask(loss, P), P, atol=1e-7)
    rep = lossaudit.check(loss, 4)
    assert rep.keeps_decision and rep.changed == 0 and rep.gap < 1e-6 and rep.precision == "double"
    assert rep.asks_for_probabilities


def test_label_smoothing_keeps_the_decision_but_not_the_probabilities():
    loss = lambda z, y: ce(z, y, label_smoothing=EPS, reduction="none")
    P = grid(5)
    assert torch.allclose(lossaudit.ask(loss, P), (1 - EPS) * P + EPS / 5, atol=1e-7)
    rep = lossaudit.check(loss, 5)
    # the answer is off by EPS |1/5 - p[k]|, which is positive and never more than EPS (1 - 1/5)
    assert rep.keeps_decision and 0.01 < rep.gap <= EPS * (1 - 1 / 5) and not rep.asks_for_probabilities


def test_class_weights_alone_keep_the_weighted_decision():
    w = torch.tensor([0.3, 1.0, 2.5, 7.0], dtype=torch.float64)
    loss = lambda z, y: ce(z, y, weight=w, reduction="none")
    P = grid(4)
    assert torch.allclose(lossaudit.ask(loss, P), norm(w * P), atol=1e-7)
    rep = lossaudit.check(loss, 4, class_weights=w)
    assert rep.keeps_decision and rep.gap < 1e-6 and rep.asks_for_probabilities


def test_weights_times_smoothing_follow_the_formula_and_change_the_decision():
    w = heavy(3, 30.0)
    loss = lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    P = grid(3)
    assert torch.allclose(lossaudit.ask(loss, P), norm(w * ((1 - EPS) * P + EPS / 3)), atol=1e-7)
    rep = lossaudit.check(loss, 3, class_weights=w)
    assert not rep.keeps_decision and rep.changed > 0
    assert rep.certain_flips == [(0, 2), (1, 2)]  # ratio 30 is past the flip at 28
    assert rep.worst["intended"] != rep.worst["chosen"]
    assert "CHANGES THE DECISION" in str(rep)


@pytest.mark.parametrize("K", [2, 3, 10, 60])
def test_flip_ratio_matches_the_closed_form(K):
    make = lambda w: lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    assert lossaudit.flip_ratio(make, K) == pytest.approx((K * (1 - EPS) + EPS) / EPS, rel=1e-4)  # 19, 28, 91, 541


@pytest.mark.parametrize("K,ratio", [(3, 30.0), (10, 200.0), (3, 1e5)])
def test_the_fix_keeps_the_decision_at_any_ratio(K, ratio):
    w = heavy(K, ratio)
    loss = lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    P = grid(K)
    h = 1 / (1 / w).sum()
    assert torch.allclose(lossaudit.ask(loss, P), norm((1 - EPS) * w * P + EPS * h), atol=1e-7)
    rep = lossaudit.check(loss, K, class_weights=w)
    assert rep.keeps_decision and rep.changed == 0 and rep.certain_flips == []


def test_the_fix_never_flips():
    make = lambda w: lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    assert lossaudit.flip_ratio(make, 3) is None


def test_focal_loss_keeps_the_decision_but_is_not_proper():
    def focal(z, y, gamma=2.0):
        logq = F.log_softmax(z, 1).gather(1, y[:, None]).squeeze(1)
        return -((1 - logq.exp()) ** gamma) * logq

    rep = lossaudit.check(focal, 3)
    assert rep.keeps_decision and rep.gap > 0.01 and not rep.asks_for_probabilities


def test_loss_objects_and_single_precision_weights_are_handled():
    w = torch.tensor([1.0, 1.0, 30.0])  # float32, reduction='mean': both are dealt with
    rep = lossaudit.check(torch.nn.CrossEntropyLoss(weight=w, label_smoothing=EPS), 3, class_weights=w)
    assert rep.precision == "single" and rep.certain_flips == [(0, 2), (1, 2)]
    fixed = lossaudit.check(fixes.CrossEntropyLoss(weight=w, label_smoothing=EPS), 3, class_weights=w)
    assert fixed.keeps_decision


def test_a_reduced_loss_is_refused_with_a_hint():
    with pytest.raises(ValueError, match="reduction='none'"):
        lossaudit.check(lambda z, y: ce(z, y), 3)


def test_first_order_method_agrees():
    w = heavy(3, 5.0)
    loss = lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    P = grid(3, n=12)
    assert torch.allclose(lossaudit.ask(loss, P, method="lbfgs"), norm(w * ((1 - EPS) * P + EPS / 3)), atol=1e-5)


# ---------------------------------------------------------------- many classes
def test_many_classes_follow_the_closed_forms():
    K = 60
    w = heavy(K, 30.0)
    library = lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    fixed = lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    P = grid(K, n=30)
    asked = norm(w * ((1 - EPS) * P + EPS / K))
    assert torch.allclose(lossaudit.ask(library, P), asked, atol=1e-6)
    assert torch.allclose(lossaudit.ask(fixed, P), norm((1 - EPS) * w * P + EPS / (1 / w).sum()), atol=1e-6)
    assert (asked.argmax(1) != (w * P).argmax(1)).any()  # the closed form itself overturns decisions on this grid
    rep = lossaudit.check(library, K, class_weights=w, n_samples=200)
    assert rep.method == "lbfgs" and rep.changed > 0 and rep.certain_flips == []  # ratio 30 is far below 541
    assert lossaudit.check(fixed, K, class_weights=w, n_samples=200).keeps_decision
    rep = lossaudit.check(lambda z, y: ce(z, y, weight=w, reduction="none"), K, class_weights=w, n_samples=200)
    assert rep.keeps_decision and rep.gap < 1e-6


def test_many_classes_past_the_flip():
    K = 60
    w = heavy(K, 600.0)  # the flip is at 541
    library = lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    rep = lossaudit.check(library, K, class_weights=w, n_samples=50)
    assert rep.certain_flips == [(k, K - 1) for k in range(K - 1)]
    assert "and so are 54 more certain inputs" in str(rep) and "weights [1, 1, 1, ..., 1, 1, 600]" in str(rep)
    fixed = lambda z, y: fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    assert lossaudit.check(fixed, K, class_weights=w, n_samples=50).keeps_decision


def test_the_method_follows_the_number_of_classes():
    loss = lambda z, y: ce(z, y, reduction="none")
    assert lossaudit.check(loss, 20, n_samples=20).method == "newton"
    rep = lossaudit.check(loss, 21, n_samples=20)
    assert rep.method == "lbfgs" and "first-order method" in str(rep)
    assert lossaudit.check(loss, 21, n_samples=20, method="newton").method == "newton"


def test_fewer_label_distributions_are_drawn_above_100_classes():
    rep = lossaudit.check(lambda z, y: ce(z, y, reduction="none"), 200)
    assert 100 < rep.tested <= 150 and rep.keeps_decision and rep.gap < 1e-6  # 150 are drawn, 600 up to 100 classes


@pytest.mark.parametrize("K", [4, 30])
def test_labels_that_cannot_occur_are_not_evaluated(K):
    sizes = []

    def loss(z, y):
        sizes.append(len(y))
        return ce(z, y, label_smoothing=EPS, reduction="none")

    setup = 3  # the first calls only find the precision the loss computes in
    certain = torch.eye(K, dtype=torch.float64)
    assert torch.allclose(lossaudit.ask(loss, certain), (1 - EPS) * certain + EPS / K, atol=1e-6)
    assert max(sizes[setup:]) == K  # one label for each of the K inputs, not K labels for each
    P = torch.zeros(3, K, dtype=torch.float64)
    P[0, :2], P[1, 2], P[2] = 0.5, 1.0, 1 / K
    del sizes[:]
    assert torch.allclose(lossaudit.ask(loss, P), (1 - EPS) * P + EPS / K, atol=1e-6)
    assert max(sizes[setup:]) == 2 + 1 + K


def test_rows_in_blocks_give_the_same_answer(monkeypatch):
    K = 30
    w = heavy(K, 30.0)
    loss = lambda z, y: ce(z, y, weight=w, label_smoothing=EPS, reduction="none")
    P = grid(K, n=10)
    monkeypatch.setattr(lossaudit.core, "_BLOCK", 3 * K * K)  # three rows at a time, and one row is left over
    assert torch.allclose(lossaudit.ask(loss, P), norm(w * ((1 - EPS) * P + EPS / K)), atol=1e-6)


def test_single_precision_with_many_classes():
    K = 30
    w = heavy(K, 30.0).float()
    rep = lossaudit.check(torch.nn.CrossEntropyLoss(weight=w), K, class_weights=w, n_samples=200)
    assert rep.precision == "single" and rep.method == "lbfgs" and rep.keeps_decision and rep.gap < 1e-3
    # single precision resolves the answer to about 1e-4
    assert rep.asks_for_probabilities and "themselves: yes" in str(rep)


@pytest.mark.parametrize("returns", [torch.float64, torch.float32])
def test_a_loss_that_computes_in_single_precision_inside(returns):
    # Keras losses take float64 scores and compute in float32; the check must not read rounding as a gap
    inside = lambda z, y: ce(z.float(), y, reduction="none").to(returns)
    rep = lossaudit.check(inside, 3)
    assert rep.precision == "single" and rep.keeps_decision and 1e-6 < rep.gap < 1e-3
    assert rep.asks_for_probabilities and "themselves: yes" in str(rep) and "checked in single precision" in str(rep)
    P = grid(3, n=20)
    assert torch.allclose(lossaudit.ask(inside, P).double(), P, atol=1e-3)
    assert lossaudit.check(lambda z, y: ce(z, y, reduction="none"), 3).precision == "double"
    # a hinge is flat wherever the margin holds; that is not taken for single precision
    assert lossaudit.check(lambda z, y: F.multi_margin_loss(z, y, reduction="none"), 2).precision == "double"


# ---------------------------------------------------------------- one-hot targets
def soft_ce(z, t, w=None):
    """Cross-entropy on targets given as rows: minus the sum of w[k] t[k] log q[k]."""
    logq = F.log_softmax(z, 1)
    return -(t * logq if w is None else w * t * logq).sum(1)


def test_a_loss_on_one_hot_targets_follows_the_closed_forms():
    # the soft-target cross-entropy asks for p, and with weights for w p / sum(w p)
    P, w = grid(4), heavy(4, 7.0)
    assert torch.allclose(lossaudit.ask(soft_ce, P, targets="one_hot"), P, atol=1e-6)
    weighted = lambda z, t: soft_ce(z, t, w)
    assert torch.allclose(lossaudit.ask(weighted, P, targets="one_hot"), norm(w * P), atol=1e-6)
    rep = lossaudit.check(weighted, 4, class_weights=w, targets="one_hot")
    assert rep.keeps_decision and rep.asks_for_probabilities and rep.precision == "double"
    # one logit per class: each asks for the probability of its class, so the largest score is the likeliest class
    rep = lossaudit.check(torch.nn.BCEWithLogitsLoss(), 4, targets="one_hot")
    assert rep.keeps_decision
    assert torch.allclose(lossaudit.ask(bce_rows, P, link="sigmoid", targets="one_hot"), P, atol=1e-6)


def bce_rows(z, t):
    return bce(z, t, reduction="none")


@pytest.mark.parametrize("K", [3, 10])
def test_pytorch_soft_targets_carry_the_same_flaw(K):
    # PyTorch smooths the target rows and then multiplies them by the weights, so the loss asks for
    # w[k] ((1 - EPS) p[k] + EPS / K) up to a factor, and a certain input flips at the same ratio as with indices
    make = lambda w: lambda z, t: ce(z, t, weight=w, label_smoothing=EPS, reduction="none")
    assert lossaudit.flip_ratio(make, K, targets="one_hot") == pytest.approx((K * (1 - EPS) + EPS) / EPS, rel=1e-4)
    P, w = grid(K), heavy(K, 30.0)
    asked = lossaudit.ask(make(w), P, targets="one_hot")
    assert torch.allclose(asked, norm(w * ((1 - EPS) * P + EPS / K)), atol=1e-6)


def test_the_wrong_form_of_targets_is_named():
    with pytest.raises(ValueError, match="pass targets='one_hot'"):
        lossaudit.check(soft_ce, 3)
    with pytest.raises(ValueError, match="pass targets='one_hot'"):
        lossaudit.flip_ratio(lambda w: lambda z, t: soft_ce(z, t, w), 3)
    with pytest.raises(ValueError, match="pass targets='one_hot'"):  # this loss raises a ValueError of its own
        lossaudit.ask(torch.nn.BCEWithLogitsLoss(), grid(3))
    nll = lambda z, y: F.nll_loss(F.log_softmax(z, 1), y, reduction="none")
    with pytest.raises(ValueError, match="pass targets='indices'"):
        lossaudit.check(nll, 3, targets="one_hot")
    with pytest.raises(ValueError, match="'indices' or 'one_hot'"):
        lossaudit.check(nll, 3, targets="soft")
    # an error that has nothing to do with the targets is passed on as it is
    with pytest.raises(AttributeError):
        lossaudit.check(lambda z, y: z.no_such_attribute, 3)
    # and so is the refusal of a mean, whatever the form of the targets
    with pytest.raises(ValueError, match="reduction='none'"):
        lossaudit.check(lambda z, t: soft_ce(z, t).mean(), 3, targets="one_hot")


# ---------------------------------------------------------------- one logit
def test_plain_bce_and_pos_weight_put_the_threshold_where_expected():
    assert lossaudit.check_binary(lambda z, y: bce(z, y, reduction="none")).threshold == pytest.approx(0.5, abs=1e-6)
    for r in (5.0, 18.0, 20.0, 100.0):
        t = torch.tensor(r, dtype=torch.float64)
        rep = lossaudit.check_binary(lambda z, y, t=t: bce(z, y, pos_weight=t, reduction="none"), pos_weight=r)
        assert rep.keeps_decision and rep.threshold == pytest.approx(1 / (1 + r), abs=1e-6)


@pytest.mark.parametrize(
    "r,verdict", [(5.0, "shifted"), (18.0, "shifted"), (20.0, "always positive"), (100.0, "always positive")]
)
def test_pos_weight_with_uniform_smoothing_moves_the_threshold(r, verdict):
    t = torch.tensor(r, dtype=torch.float64)
    rep = lossaudit.check_binary(
        lambda z, y: bce(z, (1 - EPS) * y + EPS / 2, pos_weight=t, reduction="none"), pos_weight=r
    )
    assert rep.verdict == verdict
    assert rep.threshold == pytest.approx(max(0.0, (1 / (1 + r) - EPS / 2) / (1 - EPS)), abs=1e-6)  # 0.1296, 0.0029
    assert rep.asked_when_absent == pytest.approx(r * EPS / 2 / (r * EPS / 2 + 1 - EPS / 2), abs=2e-4)


def test_monotone_is_read_off_the_probability_asked_for():
    # an absent label costs sigmoid(z), which is flat to rounding at large logits; the best logit wobbles there
    # while the probability asked for does not.  By hand: the slope at logit zero vanishes at p = 1/3.
    flat = lambda z, y: y * F.softplus(-z) + (1 - y) * torch.sigmoid(z)
    rep = lossaudit.check_binary(flat)
    assert rep.monotone and rep.threshold == pytest.approx(1 / 3, abs=1e-6)
    # the labels the wrong way round: the best logit is 1 - 2 p, which falls as the label probability rises
    reversed_labels = lambda z, y: y * (z + 1) ** 2 + (1 - y) * (z - 1) ** 2
    rep = lossaudit.check_binary(reversed_labels)
    assert not rep.monotone and "not monotone" in str(rep)


@pytest.mark.parametrize(
    "r,verdict", [(5.0, "shifted"), (8.0, "shifted"), (10.0, "always positive"), (20.0, "always positive")]
)
def test_targets_smoothed_to_s_and_one_minus_s_act_twice_as_strongly(r, verdict):
    # the convention of segmentation_models_pytorch, pytorch_toolbelt and mmpretrain: targets s and 1 - s
    s, t = EPS, torch.tensor(r, dtype=torch.float64)
    rep = lossaudit.check_binary(
        lambda z, y: bce(z, (1 - y) * s + y * (1 - s), pos_weight=t, reduction="none"), pos_weight=r
    )
    assert rep.verdict == verdict
    assert rep.threshold == pytest.approx(max(0.0, (1 / (1 + r) - s) / (1 - 2 * s)), abs=1e-6)  # 0.0833, 0.0139
    assert rep.asked_when_absent == pytest.approx(r * s / (r * s + 1 - s), abs=2e-4)
    fixed = lossaudit.check_binary(
        lambda z, y: fixes.binary_cross_entropy_with_logits(
            z, y, pos_weight=t, label_smoothing=2 * s, reduction="none"
        ),
        pos_weight=r,
    )
    assert fixed.keeps_decision and fixed.threshold == pytest.approx(1 / (1 + r), abs=1e-6)


@pytest.mark.parametrize("r", [5.0, 18.0, 20.0, 100.0])
def test_the_binary_fix_keeps_the_threshold(r):
    t = torch.tensor(r, dtype=torch.float64)
    loss = lambda z, y: fixes.binary_cross_entropy_with_logits(
        z, y, pos_weight=t, label_smoothing=EPS, reduction="none"
    )
    rep = lossaudit.check_binary(loss, pos_weight=r)
    assert rep.keeps_decision and rep.threshold == pytest.approx(1 / (1 + r), abs=1e-6)


# ---------------------------------------------------------------- the fixes as drop-in replacements
def test_fixes_equal_pytorch_where_nothing_needs_fixing():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(7, 4, generator=g, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 3, 3, 0, 1])
    w = torch.tensor([0.5, 1.0, 2.0, 8.0], dtype=torch.float64)
    for red in ("none", "sum", "mean"):
        assert torch.allclose(fixes.cross_entropy(z, y, weight=w, reduction=red), ce(z, y, weight=w, reduction=red))
        assert torch.allclose(
            fixes.cross_entropy(z, y, label_smoothing=EPS, reduction=red), ce(z, y, label_smoothing=EPS, reduction=red)
        )
        same = torch.full((4,), 3.0, dtype=torch.float64)  # equal weights: 1/weight is uniform
        assert torch.allclose(
            fixes.cross_entropy(z, y, weight=same, label_smoothing=EPS, reduction=red),
            ce(z, y, weight=same, label_smoothing=EPS, reduction=red),
        )
    t = torch.rand(7, 4, generator=g, dtype=torch.float64).round()
    assert torch.allclose(
        fixes.binary_cross_entropy_with_logits(z, t, label_smoothing=EPS), bce(z, (1 - EPS) * t + EPS / 2)
    )
    assert torch.allclose(fixes.binary_cross_entropy_with_logits(z, t, pos_weight=w), bce(z, t, pos_weight=w))


def test_fix_matches_its_definition_and_its_target_form():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(6, 3, generator=g, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 2, 0, 1])
    w = torch.tensor([1.0, 4.0, 25.0], dtype=torch.float64)
    logq = F.log_softmax(z, 1)
    h = 1 / (1 / w).sum()
    by_hand = (1 - EPS) * w[y] * -logq[torch.arange(6), y] + EPS * h * -logq.sum(1)
    got = fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    assert torch.allclose(got, by_hand)
    targets = fixes.smooth_targets(F.one_hot(y, 3).double(), w, EPS)
    assert torch.allclose(targets.sum(1), torch.ones(6, dtype=torch.float64))
    assert torch.allclose(got, ce(z, targets, weight=w, reduction="none"))
    assert torch.allclose(
        fixes.cross_entropy(z, F.one_hot(y, 3).double(), weight=w, label_smoothing=EPS, reduction="none"), by_hand
    )
    assert torch.allclose(fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS), by_hand.sum() / w[y].sum())


def test_fix_handles_images_ignored_pixels_and_zero_weights():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 4, 5, generator=g, dtype=torch.float64)
    y = torch.randint(0, 3, (2, 4, 5), generator=g)
    y[0, 0, :2] = -100
    w = torch.tensor([1.0, 4.0, 25.0], dtype=torch.float64)
    got = fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS, reduction="none")
    flat_z, flat_y = z.permute(0, 2, 3, 1).reshape(-1, 3), y.reshape(-1)
    keep = flat_y != -100
    ref = fixes.cross_entropy(flat_z[keep], flat_y[keep], weight=w, label_smoothing=EPS, reduction="none")
    assert got.shape == y.shape and torch.allclose(got.reshape(-1)[keep], ref)
    assert bool((got.reshape(-1)[~keep] == 0).all())
    assert torch.allclose(fixes.cross_entropy(z, y, weight=w, label_smoothing=EPS), ref.sum() / w[flat_y[keep]].sum())
    w0 = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)  # a switched-off class takes no smoothing mass
    loss = lambda s, t: fixes.cross_entropy(s, t, weight=w0, label_smoothing=EPS, reduction="none")
    rep = lossaudit.check(loss, 3, class_weights=w0)
    assert rep.keeps_decision


# ---------------------------------------------------------------- a library, when it is installed
def test_timm_multilabel_bce_with_smoothing_and_pos_weight():
    timm_loss = pytest.importorskip("timm.loss")

    def make(**options):
        fn = timm_loss.create_classification_loss("bce", multi_label=True, **options)
        fn.reduction = "none"
        return lambda z, y: fn(z[:, None], y[:, None]).reshape(-1)

    assert lossaudit.check_binary(make(pos_weight=20.0), pos_weight=20).keeps_decision
    rep = lossaudit.check_binary(make(smoothing=EPS, pos_weight=20.0), pos_weight=20)
    assert rep.verdict == "always positive"
    rep = lossaudit.check_binary(make(smoothing=EPS, pos_weight=5.0), pos_weight=5)
    assert rep.threshold == pytest.approx((1 / 6 - EPS / 2) / (1 - EPS), abs=1e-4)

"""Label smoothing that keeps the decision when classes are weighted.

A weight that multiplies a label term also multiplies the smoothing mass in that term.  With uniform smoothing a
heavy class therefore receives more smoothing mass than a light one, and the decision moves towards heavy classes.
Smoothing towards 1/weight instead gives every class the same weighted mass, so the decision stays where the weights
alone put it.  The functions here take the keyword arguments of their PyTorch namesakes, except the deprecated
`size_average` and `reduce`, and the one-logit loss gains `label_smoothing`.  They differ from PyTorch only in where
the smoothing mass goes; without weights, or without smoothing, they return the same values.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "smooth_targets",
    "cross_entropy",
    "binary_cross_entropy_with_logits",
    "CrossEntropyLoss",
    "BCEWithLogitsLoss",
]


def _centre(weight: torch.Tensor) -> torch.Tensor:
    """Smoothing distribution proportional to 1/weight (classes with weight zero receive nothing)."""
    if bool((weight < 0).any()):
        raise ValueError("weights must not be negative")
    inverse = torch.where(weight > 0, 1.0 / weight.clamp(min=torch.finfo(weight.dtype).tiny), torch.zeros_like(weight))
    return inverse / inverse.sum()


def smooth_targets(
    onehot: torch.Tensor, weight: torch.Tensor | None = None, label_smoothing: float = 0.1, dim: int = 1
) -> torch.Tensor:
    """(1 - label_smoothing) * onehot + label_smoothing * c, with c proportional to 1/weight along `dim`.

    Pass the result as probability targets to a weighted loss that applies no smoothing of its own.
    """
    K = onehot.shape[dim]
    if weight is None:
        c = torch.full((K,), 1.0 / K, dtype=onehot.dtype, device=onehot.device)
    else:
        c = _centre(weight.to(onehot.dtype))
    shape = [1] * onehot.dim()
    shape[dim] = K
    return (1 - label_smoothing) * onehot + label_smoothing * c.reshape(shape)


def cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """torch.nn.functional.cross_entropy with the smoothing mass placed proportionally to 1/weight.

    Per example:  (1 - eps) * w[y] * (-log q[y])  +  eps * h * sum_k (-log q[k]),   h = 1 / sum_j (1 / w[j]).
    Its minimiser is q[k] proportional to (1 - eps) * w[k] * p[k] + eps * h, so the largest q is the largest
    w[k] * p[k] for every eps.  Reductions follow PyTorch: with class-index targets 'mean' divides by the summed
    weights of the targets, with probability targets by the number of examples.
    """
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")
    if weight is None or label_smoothing == 0.0:
        return F.cross_entropy(  # lossaudit: ignore (here the weight is None or the smoothing is zero)
            input,
            target,
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    logp = F.log_softmax(input, dim=1)
    w = weight.to(logp.dtype)
    centre = _centre(w)
    shape = [1, -1] + [1] * (input.dim() - 2)
    if target.is_floating_point():  # probability targets
        t = (1 - label_smoothing) * target + label_smoothing * centre.reshape(shape)
        loss = -(w.reshape(shape) * t * logp).sum(1)
        if reduction == "none":
            return loss
        return loss.sum() if reduction == "sum" else loss.mean()
    keep = target != ignore_index
    safe = target.masked_fill(~keep, 0)
    wy = w[safe]
    nll = -logp.gather(1, safe.unsqueeze(1)).squeeze(1)
    spread = -((w * centre).reshape(shape) * logp).sum(1)  # w[k] * c[k] is the same number h for every class
    loss = ((1 - label_smoothing) * wy * nll + label_smoothing * spread).masked_fill(~keep, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / (wy * keep).sum()


def binary_cross_entropy_with_logits(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
    pos_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """binary_cross_entropy_with_logits with targets smoothed towards 1 / (1 + pos_weight) instead of 1/2.

    The best logit is then positive exactly when the label probability exceeds 1 / (1 + pos_weight), the same
    threshold as without smoothing.  Without pos_weight this is ordinary smoothing towards 1/2.
    """
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=input.dtype, device=input.device)
    smoothed = target * (1 - label_smoothing) + label_smoothing / (2.0 if pw is None else 1 + pw)
    return F.binary_cross_entropy_with_logits(input, smoothed, weight=weight, pos_weight=pw, reduction=reduction)


class CrossEntropyLoss(torch.nn.Module):
    """Module form of `cross_entropy`: the keyword arguments of torch.nn.CrossEntropyLoss that are not deprecated."""

    weight: torch.Tensor | None

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("weight", weight)
        self.ignore_index, self.reduction, self.label_smoothing = ignore_index, reduction, label_smoothing

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


class BCEWithLogitsLoss(torch.nn.Module):
    """Module form of `binary_cross_entropy_with_logits`: the keyword arguments of torch.nn.BCEWithLogitsLoss that are
    not deprecated, and `label_smoothing`.
    """

    weight: torch.Tensor | None
    pos_weight: torch.Tensor | None

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
        pos_weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("pos_weight", pos_weight)
        self.reduction, self.label_smoothing = reduction, label_smoothing

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return binary_cross_entropy_with_logits(
            input,
            target,
            weight=self.weight,
            reduction=self.reduction,
            pos_weight=self.pos_weight,
            label_smoothing=self.label_smoothing,
        )

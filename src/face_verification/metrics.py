"""Metric helpers for classification accuracy and face verification."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn import metrics as sk_metrics


class AverageMeter:
    """Tracks a running average of a scalar value."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> List[torch.Tensor]:
    """Top-k classification accuracy, as a percentage."""
    maxk = min(max(topk), output.size(1))
    batch_size = target.size(0)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    return [correct[:min(k, maxk)].reshape(-1).float().sum(0) * 100.0 / batch_size for k in topk]


def verification_metrics(labels: Sequence[int], scores: Sequence[float], fprs: Sequence[str]) -> Dict:
    """Equal error rate, AUC, best-threshold accuracy, and TPR at fixed FPRs.

    ``scores`` should be a similarity score (e.g. cosine similarity) where
    higher means "more likely a match"; ``labels`` are 1 for a match and 0
    otherwise.
    """
    fpr, tpr, _ = sk_metrics.roc_curve(labels, scores, pos_label=1)
    roc = interp1d(fpr, tpr)
    eer = 100.0 * brentq(lambda x: 1.0 - x - roc(x), 0.0, 1.0)
    auc = 100.0 * sk_metrics.auc(fpr, tpr)

    tnr = 1.0 - fpr
    pos_num = list(labels).count(1)
    neg_num = list(labels).count(0)
    acc = 100.0 * max(tpr * pos_num + tnr * neg_num) / len(labels)

    tprs_at_fpr = [(f"TPR@FPR={fpr_val}", 100.0 * roc(float(fpr_val))) for fpr_val in fprs]

    return {"ACC": acc, "EER": eer, "AUC": auc, "TPRs": tprs_at_fpr}

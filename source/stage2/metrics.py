import torch
from torch.nn import functional as F


def interval_terms(prediction, target):
    low, high = prediction.unbind(-1)
    truth_low, truth_high = target.unbind(-1)
    intersection = (torch.minimum(high, truth_high) - torch.maximum(low, truth_low)).clamp_min(0)
    predicted_length = (high - low).clamp_min(0)
    true_length = (truth_high - truth_low).clamp_min(0)
    union = predicted_length + true_length - intersection
    # Two empty sets match. Empty versus nonempty has zero overlap.
    iou = torch.where(union <= 1e-8, torch.ones_like(union), intersection / union.clamp_min(1e-8))
    return iou, intersection, predicted_length, true_length


def vop_loss(prediction, target, alpha=.2, unsafe_weight=1.0, nonempty_logit=None, empty_weight=0.0):
    iou = interval_terms(prediction, target)[0]
    if unsafe_weight == 1.0 and nonempty_logit is None:
        mse = (prediction - target).square().mean()
        iou_loss = (1 - iou).mean()
        return alpha * iou_loss + (1 - alpha) * mse, {'iou_loss': iou_loss, 'mse': mse}

    truth_nonempty = (target[..., 1] - target[..., 0]) > 1e-4
    low_diff = prediction[..., 0] - target[..., 0]
    high_diff = prediction[..., 1] - target[..., 1]
    # False-safe errors: predicted low < truth low, or predicted high > truth high.
    w_low = torch.where(low_diff < 0.0, unsafe_weight, 1.0)
    w_high = torch.where(high_diff > 0.0, unsafe_weight, 1.0)
    asym_err = 0.5 * (w_low * low_diff.square() + w_high * high_diff.square())

    if nonempty_logit is not None:
        # Supervise regression/IoU on non-empty directions, and gate empty directions via weighted BCE.
        nonempty_f = truth_nonempty.float()
        denom = nonempty_f.sum().clamp_min(1.0)
        mse = (asym_err * nonempty_f).sum() / denom
        iou_loss = ((1.0 - iou) * nonempty_f).sum() / denom
        # Upweight empty directions (rare ~2-5% class) so empty-set recall is high and conservative.
        bce_raw = F.binary_cross_entropy_with_logits(nonempty_logit, nonempty_f, reduction='none')
        bce_weight = torch.where(truth_nonempty, 1.0, float(max(unsafe_weight, 4.0)))
        empty_bce = (bce_raw * bce_weight).mean()
        # Also penalize gated predicted width on empty directions to discourage false-safe leaks.
        prob_nonempty = nonempty_logit.sigmoid()
        empty_width_pen = (prob_nonempty * (prediction[..., 1] - prediction[..., 0]).clamp_min(0.0) * (1.0 - nonempty_f)).mean()
        total = alpha * iou_loss + (1.0 - alpha) * mse + empty_weight * (empty_bce + 0.5 * empty_width_pen)
        return total, {'iou_loss': iou_loss, 'mse': mse, 'empty_bce': empty_bce}

    mse = asym_err.mean()
    iou_loss = (1 - iou).mean()
    return alpha * iou_loss + (1 - alpha) * mse, {'iou_loss': iou_loss, 'mse': mse}


@torch.no_grad()
def batch_metrics(prediction, target, alpha=.2, unsafe_weight=1.0, nonempty_logit=None, empty_weight=0.0):
    gated = (torch.where(nonempty_logit[..., None] >= 0.0, prediction, torch.zeros_like(prediction))
             if nonempty_logit is not None else prediction)
    iou, intersection, predicted, truth = interval_terms(gated, target)
    loss, terms = vop_loss(prediction, target, alpha, unsafe_weight=unsafe_weight,
                           nonempty_logit=nonempty_logit, empty_weight=empty_weight)
    truth_empty = truth <= 1e-4
    pred_empty = predicted <= 0.05
    empty_total = float(truth_empty.sum())
    empty_recall = float((truth_empty & pred_empty).sum()) / empty_total if empty_total > 0 else 1.0
    return dict(loss=float(loss), iou=float(iou.mean()), mse=float((gated - target).square().mean()),
                boundary_mae_mps=float((gated - target).abs().mean()),
                unsafe_length_mps=float((predicted - intersection).mean()),
                missed_safe_length_mps=float((truth - intersection).mean()),
                empty_recall=empty_recall)

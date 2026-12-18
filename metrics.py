"""Bag-level and instance-level evaluation (Appendix C)."""
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score


@torch.no_grad()
def evaluate_bag(model, loader, device) -> Dict[str, float]:
    """Bag mAP and bag macro-F1. Checkpoint selection reads only these."""
    model.eval()
    probs, labels = [], []
    for batch in loader:
        out = model(batch["x"].to(device))
        probs.append(torch.sigmoid(out["bag_logits"]).cpu().numpy())
        labels.append(batch["y_bag"].numpy())
    p, t = np.vstack(probs), np.vstack(labels)

    aps = [average_precision_score(t[:, c], p[:, c])
           for c in range(t.shape[1]) if len(np.unique(t[:, c])) == 2]
    pred = (p >= 0.5).astype(np.int32)
    return {"bag_mAP": float(np.mean(aps)) if aps else 0.0,
            "bag_macro_f1": float(f1_score(t, pred, average="macro", zero_division=0))}


def _instance_metrics(pred: np.ndarray, true: np.ndarray, n_classes: int) -> Dict[str, float]:
    labels = list(range(n_classes))
    return {"inst_acc": float((pred == true).mean()),
            "inst_macro_f1": float(f1_score(true, pred, average="macro", labels=labels,
                                            zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(true, pred, labels=labels))}


@torch.no_grad()
def evaluate_instances(model, loader, device, n_classes: int,
                       background: bool = False) -> Dict[str, float]:
    """Instance accuracy, macro-F1 and Cohen's kappa over all timesteps, pooled across bags.

    Each timestep is labelled with the argmax of its class scores. On datasets with background
    timesteps (label -1), a timestep is predicted as background when no class probability
    ``sigmoid(s)`` reaches 0.5, and background is scored as one more class. ``fg_acc`` and
    ``fg_kappa`` are then computed on the foreground timesteps only, with each prediction taken
    as the highest-scoring class.
    """
    model.eval()
    preds, forced, trues = [], [], []
    for batch in loader:
        s = model(batch["x"].to(device))["inst_logits"]
        top = s.argmax(dim=-1)
        y = batch["y_dense"]
        if background:
            fired = torch.sigmoid(s).gather(-1, top.unsqueeze(-1)).squeeze(-1) >= 0.5
            preds.append(torch.where(fired, top, torch.full_like(top, n_classes)).cpu().numpy())
            forced.append(top.cpu().numpy())
            y = torch.where(y < 0, torch.full_like(y, n_classes), y)
        else:
            preds.append(top.cpu().numpy())
        trues.append(y.numpy())

    pred, true = np.concatenate(preds).reshape(-1), np.concatenate(trues).reshape(-1)
    if not background:
        return _instance_metrics(pred, true, n_classes)

    results = _instance_metrics(pred, true, n_classes + 1)
    keep = true != n_classes
    fg = _instance_metrics(np.concatenate(forced).reshape(-1)[keep], true[keep], n_classes)
    results.update(fg_acc=fg["inst_acc"], fg_kappa=fg["cohen_kappa"])
    return results


def is_better(new: Dict[str, float], best: Optional[Dict[str, float]]) -> bool:
    """Validation bag mAP, ties broken by bag macro-F1. No timestep label enters selection."""
    if best is None:
        return True
    for key in ("bag_mAP", "bag_macro_f1"):
        a, b = round(new[key], 4), round(best[key], 4)
        if a != b:
            return a > b
    return False

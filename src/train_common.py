"""Shared, modality-agnostic training / evaluation utilities.

Leakage rules enforced here:
  * class weights are computed from the outer-fold TRAINING labels only;
  * early stopping uses an INNER validation split made of training speakers only
    (StratifiedGroupKFold on the training speakers) — the outer test fold is never seen
    until the final prediction.
"""

from __future__ import annotations

import copy
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# ----------------------------------------------------------------------------- splits / weights
def inner_train_val_split(
    y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Speaker-disjoint inner split of the outer TRAINING set (≈1/n_splits of speakers → val)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(np.zeros(len(y)), y, groups))
    assert not set(groups[tr]) & set(groups[va])
    return tr, va


def balanced_class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    """w_c = N / (K * n_c), computed from training labels only."""
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    assert (counts > 0).all(), "A class is missing from the training fold."
    return torch.tensor(len(y_train) / (n_classes * counts), dtype=torch.float32)


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


# ----------------------------------------------------------------------------- training loop
Batch = Tuple[torch.Tensor, ...]


def _batches(n: int, bs: int, shuffle: bool, gen: Optional[torch.Generator], device: Optional[torch.device] = None):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    if device is not None:
        order = order.to(device)
    for i in range(0, n, bs):
        yield order[i : i + bs]


@torch.no_grad()
def predict_proba(model: nn.Module, inputs: Sequence[torch.Tensor], bs: int = 256) -> np.ndarray:
    model.eval()
    dev = inputs[0].device
    out = []
    for idx in _batches(len(inputs[0]), bs, False, None, device=dev):
        out.append(torch.softmax(model(*[x[idx] for x in inputs]), dim=1))
    return torch.cat(out).float().cpu().numpy()


def train_model(
    model: nn.Module,
    train_inputs: Sequence[torch.Tensor],
    y_train: torch.Tensor,
    val_inputs: Sequence[torch.Tensor],
    y_val: np.ndarray,
    class_weights: torch.Tensor,
    hp: Dict,
    device: torch.device,
    seed: int,
    augment: Optional[Callable[[List[torch.Tensor]], List[torch.Tensor]]] = None,
) -> Tuple[nn.Module, Dict]:
    """Weighted-CE training with AdamW + cosine LR; keeps the epoch with the best inner-val macro-F1."""
    gen = torch.Generator().manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["max_epochs"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best = {"macro_f1": -1.0, "epoch": -1}
    best_state = copy.deepcopy(model.state_dict())
    history, bad_epochs = [], 0
    for epoch in range(hp["max_epochs"]):
        model.train()
        t0, n_seen = time.time(), 0
        run_loss = torch.zeros((), device=device)
        for idx in _batches(len(y_train), hp["batch_size"], True, gen, device=device):
            xb = [x[idx] for x in train_inputs]
            if augment is not None:
                xb = augment(xb)
            yb = y_train[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*xb), yb)
            loss.backward()
            opt.step()
            run_loss += loss.detach() * len(idx)
            n_seen += len(idx)
        sched.step()

        val_pred = predict_proba(model, val_inputs).argmax(1)
        m = compute_metrics(y_val, val_pred)
        history.append({"epoch": epoch, "train_loss": float(run_loss.item()) / n_seen, **{f"val_{k}": v for k, v in m.items()},
                        "sec": round(time.time() - t0, 1)})
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= hp["patience"]:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best["epoch"], "best_val_macro_f1": best["macro_f1"], "history": history}


# ----------------------------------------------------------------------------- reporting
def summarize_oof(
    oof: pd.DataFrame, classes: List[str], title: str, fig_path, table_prefix
) -> Dict:
    """Overall + per-fold metrics, per-class report and confusion matrix from out-of-fold predictions."""
    y, p = oof["y_true"].values, oof["y_pred"].values
    overall = compute_metrics(y, p)
    per_fold = [
        {"fold": int(k), **compute_metrics(g["y_true"].values, g["y_pred"].values)} for k, g in oof.groupby("fold")
    ]
    pf = pd.DataFrame(per_fold)
    report = classification_report(y, p, labels=range(len(classes)), target_names=classes, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).T.round(4).to_csv(f"{table_prefix}_classification_report.csv")
    pf.round(4).to_csv(f"{table_prefix}_per_fold.csv", index=False)

    cm = confusion_matrix(y, p, labels=range(len(classes)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    annot = np.array([[f"{cm_norm[i, j]:.2f}\n({cm[i, j]})" for j in range(len(classes))] for i in range(len(classes))])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=classes,
                yticklabels=classes, cbar_kws={"label": "row-normalised (recall)"}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\nAcc={overall['accuracy']:.3f}  MacroF1={overall['macro_f1']:.3f}  "
                 f"BalAcc={overall['balanced_accuracy']:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    return {
        "overall": overall,
        "per_fold_mean": pf.drop(columns="fold").mean().to_dict(),
        "per_fold_std": pf.drop(columns="fold").std(ddof=1).to_dict(),
        "per_fold": per_fold,
        "per_class_f1": {c: report[c]["f1-score"] for c in classes},
        "confusion_matrix": cm.tolist(),
    }

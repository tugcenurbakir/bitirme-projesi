"""Speaker-independent 5-fold training + out-of-fold (OOF) evaluation.

Usage:
  python src/train.py --modality audio --dataset all

For every outer fold k (identical folds for all modalities, from the manifest):
  1. train speakers / test speakers come from the fixed ``fold`` column;
  2. normalisation statistics + class weights  <- outer TRAINING speakers only;
  3. inner speaker-disjoint validation split (training speakers only) -> early stopping;
  4. predict the untouched outer TEST speakers -> OOF predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from config import PROJECT_ROOT, load_config, resolve_path
from models import AudioCNN
from splits import iter_folds, load_manifest
from train_common import (
    balanced_class_weights,
    inner_train_val_split,
    predict_proba,
    summarize_oof,
    train_model,
)
from utils import get_device, set_seed


# ----------------------------------------------------------------------------- audio specifics
def spec_augment(freq_mask: int, time_mask: int):
    """Vectorised SpecAugment (one frequency + one time mask per sample); masked value = 0 (= train mean)."""

    def _aug(xb: List[torch.Tensor]) -> List[torch.Tensor]:
        x = xb[0]
        B, _, F, T = x.shape
        dev = x.device
        f_w = torch.randint(0, freq_mask + 1, (B, 1), device=dev)
        f_0 = (torch.rand(B, 1, device=dev) * (F - f_w)).long()
        t_w = torch.randint(0, time_mask + 1, (B, 1), device=dev)
        t_0 = (torch.rand(B, 1, device=dev) * (T - t_w)).long()
        fr = torch.arange(F, device=dev).unsqueeze(0)
        tr = torch.arange(T, device=dev).unsqueeze(0)
        fmask = ((fr >= f_0) & (fr < f_0 + f_w)).view(B, 1, F, 1)
        tmask = ((tr >= t_0) & (tr < t_0 + t_w)).view(B, 1, 1, T)
        return [x.masked_fill(fmask | tmask, 0.0)] + xb[1:]

    return _aug


def prepare_audio(X: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Per-Mel-band standardisation with statistics from TRAINING clips only."""
    tr = X[train_idx]
    mean = tr.mean(axis=(0, 2), keepdims=True)  # (1, 64, 1)
    std = tr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xn = ((X - mean) / std)[:, None].astype(np.float32)  # (N, 1, 64, T)
    return Xn, {"mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()}


# ----------------------------------------------------------------------------- driver
def run(dataset: str, modality: str, cfg: Dict) -> Dict:
    seed, classes = cfg["random_seed"], cfg["common_emotions"]
    hp = cfg["training"][modality]
    device = get_device()
    fdir = resolve_path(cfg["paths"]["features_dir"])
    mdir = resolve_path(cfg["paths"]["models_dir"])
    pdir = resolve_path(cfg["paths"]["predictions_dir"])
    for d in (mdir, pdir):
        d.mkdir(parents=True, exist_ok=True)

    df = load_manifest(dataset)
    ids = pd.read_csv(fdir / f"{dataset}_clip_ids.csv", dtype={"clip_id": str})
    assert (ids.clip_id.values == df.clip_id.values).all()
    y_all = df["label_idx"].values.astype(np.int64)
    groups = df["speaker_id"].values

    if modality == "audio":
        X_raw = np.load(fdir / f"{dataset}_logmel.npy").astype(np.float32)
    else:
        raise NotImplementedError(modality)

    oof_rows, fold_logs = [], []
    t_start = time.time()
    for k, train_idx, test_idx in iter_folds(df, cfg["n_splits"]):
        set_seed(seed + k)
        # --- leakage-safe preprocessing (train speakers only)
        X, norm_stats = prepare_audio(X_raw, train_idx)
        cw = balanced_class_weights(y_all[train_idx], len(classes))
        in_tr, in_va = inner_train_val_split(y_all[train_idx], groups[train_idx], cfg["training"]["inner_val_splits"],
                                             seed + k)
        tr_idx, va_idx = train_idx[in_tr], train_idx[in_va]
        assert not set(groups[tr_idx]) & set(groups[test_idx]) and not set(groups[va_idx]) & set(groups[test_idx])

        Xt = torch.from_numpy(X).to(device)
        yt = torch.from_numpy(y_all).to(device)
        model = AudioCNN(len(classes), hp["dropout"])
        aug = spec_augment(**hp["spec_augment"])
        model, log = train_model(model, [Xt[tr_idx]], yt[tr_idx], [Xt[va_idx]], y_all[va_idx], cw, hp, device,
                                 seed + k, augment=aug)

        proba = predict_proba(model, [Xt[test_idx]])
        for j, i in enumerate(test_idx):
            oof_rows.append({"clip_id": df.clip_id[i], "speaker_id": groups[i], "fold": k,
                             "y_true": int(y_all[i]), "y_pred": int(proba[j].argmax()),
                             **{f"p_{c}": float(proba[j, c_i]) for c_i, c in enumerate(classes)}})
        test_acc = float((proba.argmax(1) == y_all[test_idx]).mean())
        torch.save({"state_dict": model.state_dict(), "norm_stats": norm_stats, "classes": classes,
                    "hp": hp, "fold": k}, mdir / f"{dataset}_{modality}_fold{k}.pt")
        fold_logs.append({"fold": k, "n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(test_idx),
                          "class_weights": [round(float(w), 4) for w in cw], **{kk: v for kk, v in log.items()
                                                                                 if kk != "history"},
                          "test_accuracy": test_acc, "history": log["history"]})
        print(f"  [{dataset}/{modality}] fold {k}: best_epoch={log['best_epoch']:2d} "
              f"val_F1={log['best_val_macro_f1']:.3f} test_acc={test_acc:.3f} "
              f"({time.time() - t_start:.0f}s)", flush=True)
        del Xt
        if device.type == "mps":
            torch.mps.empty_cache()

    oof = pd.DataFrame(oof_rows).sort_values("clip_id").reset_index(drop=True)
    assert len(oof) == len(df) and oof.clip_id.is_unique, "OOF must cover every clip exactly once"
    oof["label"] = oof.y_true.map(dict(enumerate(classes)))
    oof["pred_label"] = oof.y_pred.map(dict(enumerate(classes)))
    oof.to_csv(pdir / f"{dataset}_{modality}_oof.csv", index=False)

    tag = f"{dataset}_{modality}"
    summary = summarize_oof(oof, classes, f"{dataset.upper()} — {modality} (OOF, speaker-independent 5-fold)",
                            PROJECT_ROOT / "reports" / "figures" / f"cm_{tag}.png",
                            PROJECT_ROOT / "reports" / "tables" / tag)
    summary["folds"] = fold_logs
    summary["device"] = str(device)
    summary["train_seconds"] = round(time.time() - t_start, 1)
    (PROJECT_ROOT / "reports" / f"metrics_{tag}.json").write_text(json.dumps(summary, indent=2))
    o = summary["overall"]
    print(f"[{tag}] OOF  Acc={o['accuracy']:.4f}  MacroF1={o['macro_f1']:.4f}  BalAcc={o['balanced_accuracy']:.4f}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["audio"], required=True)
    ap.add_argument("--dataset", choices=["crema_d", "ravdess", "all"], default="all")
    args = ap.parse_args()
    cfg = load_config()
    for ds in (["ravdess", "crema_d"] if args.dataset == "all" else [args.dataset]):
        run(ds, args.modality, cfg)


if __name__ == "__main__":
    main()

"""Speaker-independent 5-fold splits (StratifiedGroupKFold, seed=42) + leakage validation.

The SAME fold assignment file is consumed by the audio, video and multimodal models, which
guarantees that every modality is evaluated on identical held-out speakers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import load_config, resolve_path


def assign_folds(df: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    """Add a ``fold`` column: the fold in which each clip (and its speaker) is the TEST set."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df = df.sort_values("clip_id").reset_index(drop=True)  # deterministic order
    df["fold"] = -1
    for fold, (_, test_idx) in enumerate(sgkf.split(df, y=df["label_idx"], groups=df["speaker_id"])):
        df.loc[test_idx, "fold"] = fold
    return df


def validate_no_leakage(df: pd.DataFrame, n_splits: int) -> Dict[str, object]:
    """Hard assertions that guarantee zero speaker leakage. Raises AssertionError on violation."""
    assert (df["fold"] >= 0).all(), "Some clips were not assigned to any test fold."
    assert df["clip_id"].is_unique, "Duplicate clip_id in manifest."

    # 1) Each speaker appears in exactly one test fold
    folds_per_speaker = df.groupby("speaker_id")["fold"].nunique()
    assert (folds_per_speaker == 1).all(), "A speaker appears in more than one test fold!"

    # 2) For every fold, train speakers ∩ test speakers = ∅
    per_fold = []
    for k in range(n_splits):
        test_spk = set(df.loc[df.fold == k, "speaker_id"])
        train_spk = set(df.loc[df.fold != k, "speaker_id"])
        overlap = train_spk & test_spk
        assert not overlap, f"Fold {k}: speaker leakage {overlap}"
        per_fold.append(
            {
                "fold": k,
                "n_train_speakers": len(train_spk),
                "n_test_speakers": len(test_spk),
                "n_train_clips": int((df.fold != k).sum()),
                "n_test_clips": int((df.fold == k).sum()),
                "speaker_overlap": len(overlap),
                "test_speakers": ",".join(sorted(s.split("_")[-1] for s in test_spk)),
            }
        )

    # 3) Test folds partition the data exactly once
    assert sum(p["n_test_clips"] for p in per_fold) == len(df)
    return {"per_fold": per_fold, "n_speakers": df["speaker_id"].nunique(), "n_clips": len(df)}


def manifest_path(dataset: str) -> Path:
    cfg = load_config()
    return resolve_path(cfg["paths"]["processed_dir"]) / f"{dataset}_manifest.csv"


def load_manifest(dataset: str) -> pd.DataFrame:
    """Load the manifest (with fixed ``fold`` column) for 'crema_d' or 'ravdess'."""
    return pd.read_csv(manifest_path(dataset), dtype={"speaker_id": str, "clip_id": str})


def iter_folds(df: pd.DataFrame, n_splits: int = 5) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold, train_idx, test_idx) — identical for every modality."""
    for k in range(n_splits):
        test_idx = np.where(df["fold"].values == k)[0]
        train_idx = np.where(df["fold"].values != k)[0]
        assert not set(df.speaker_id.values[train_idx]) & set(df.speaker_id.values[test_idx])
        yield k, train_idx, test_idx

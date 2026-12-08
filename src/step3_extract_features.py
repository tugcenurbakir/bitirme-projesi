"""Step 3: extract compact float16 feature caches (audio log-Mel + video MobileNetV3 embeddings).

Outputs (row order == manifest row order, verified by a saved clip_id index):
  artifacts/features/{dataset}_logmel.npy        (N, 64, 188)  float16
  artifacts/features/{dataset}_video_frames.npy  (N, 5, 576)   float16  (per-frame embeddings)
  artifacts/features/{dataset}_video_mean.npy    (N, 576)      float16  (mean over 5 frames)
  artifacts/features/{dataset}_clip_ids.csv

Usage:
  python src/step3_extract_features.py --dataset all --modality all
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import PROJECT_ROOT, load_config, resolve_path
from features_audio import extract_logmel
from features_video import FrozenMobileNetV3Small, frames_to_tensor, sample_frames
from splits import load_manifest
from utils import get_device, set_seed

RAW_ROOT = resolve_path("data/raw")


def features_dir(cfg: Dict[str, Any]) -> Path:
    d = resolve_path(cfg["paths"]["features_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- audio
def _audio_worker(rel_path: str, acfg: Dict[str, Any]) -> np.ndarray:
    return extract_logmel(str(RAW_ROOT / rel_path), acfg).astype(np.float16)


def extract_audio(dataset: str, cfg: Dict[str, Any], workers: int) -> Dict[str, Any]:
    df = load_manifest(dataset)
    acfg = cfg["audio"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(partial(_audio_worker, acfg=acfg), df["audio_path"], chunksize=32))
    arr = np.stack(feats).astype(np.float16)
    out = features_dir(cfg) / f"{dataset}_logmel.npy"
    np.save(out, arr)
    return {"file": out.name, "shape": list(arr.shape), "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- video
class FrameDataset(Dataset):
    def __init__(self, rel_paths, num_frames: int, size: int) -> None:
        self.paths = list(rel_paths)
        self.num_frames, self.size = num_frames, size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        frames = sample_frames(str(RAW_ROOT / self.paths[i]), self.num_frames, self.size)
        return frames_to_tensor(frames)  # (T,3,H,W)


def extract_video(dataset: str, cfg: Dict[str, Any], workers: int, batch_size: int = 16) -> Dict[str, Any]:
    df = load_manifest(dataset)
    vcfg = cfg["video"]
    device = get_device()
    model = FrozenMobileNetV3Small().to(device)
    loader = DataLoader(
        FrameDataset(df["video_path"], vcfg["num_frames"], vcfg["image_size"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    t0 = time.time()
    chunks = []
    for b, x in enumerate(loader):
        B, T = x.shape[:2]
        emb = model(x.view(B * T, *x.shape[2:]).to(device)).view(B, T, -1)
        chunks.append(emb.float().cpu().numpy().astype(np.float16))
        if b % 50 == 0:
            done = min((b + 1) * batch_size, len(df))
            print(f"  [{dataset}] video {done}/{len(df)}  ({time.time() - t0:.0f}s)", flush=True)
    frames = np.concatenate(chunks)
    assert frames.shape == (len(df), vcfg["num_frames"], vcfg["embedding_dim"]), frames.shape
    fdir = features_dir(cfg)
    np.save(fdir / f"{dataset}_video_frames.npy", frames)
    np.save(fdir / f"{dataset}_video_mean.npy", frames.astype(np.float32).mean(axis=1).astype(np.float16))
    return {
        "file": f"{dataset}_video_mean.npy",
        "shape_frames": list(frames.shape),
        "device": str(device),
        "seconds": round(time.time() - t0, 1),
    }


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["crema_d", "ravdess", "all"], default="all")
    ap.add_argument("--modality", choices=["audio", "video", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["random_seed"])
    datasets = ["ravdess", "crema_d"] if args.dataset == "all" else [args.dataset]

    log_path = PROJECT_ROOT / "reports" / "step3_extraction_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    for ds in datasets:
        df = load_manifest(ds)
        df[["clip_id", "speaker_id", "label", "fold"]].to_csv(features_dir(cfg) / f"{ds}_clip_ids.csv", index=False)
        log.setdefault(ds, {})
        if args.modality in ("audio", "all"):
            print(f"[{ds}] extracting audio log-Mel ...", flush=True)
            log[ds]["audio"] = extract_audio(ds, cfg, args.workers)
            print(f"  -> {log[ds]['audio']}", flush=True)
        if args.modality in ("video", "all"):
            print(f"[{ds}] extracting video embeddings ...", flush=True)
            log[ds]["video"] = extract_video(ds, cfg, args.workers)
            print(f"  -> {log[ds]['video']}", flush=True)
        log_path.write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

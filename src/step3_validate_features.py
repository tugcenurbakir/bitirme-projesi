"""Step 3 validation: check cached features for shape, dtype, NaN/Inf, alignment with the manifest,
disk footprint, and save qualitative figures (example log-Mels and sampled frames)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROJECT_ROOT, load_config, resolve_path
from features_video import sample_frames
from splits import load_manifest

RAW_ROOT = resolve_path("data/raw")


def validate(dataset: str, cfg) -> dict:
    fdir = resolve_path(cfg["paths"]["features_dir"])
    df = load_manifest(dataset)
    ids = pd.read_csv(fdir / f"{dataset}_clip_ids.csv", dtype={"clip_id": str})
    assert (ids["clip_id"].values == df["clip_id"].values).all(), "Cache row order != manifest order"

    a, cfg_a, cfg_v = cfg["audio"], cfg["audio"], cfg["video"]
    n_frames_t = 1 + int(round(a["sample_rate"] * a["duration_sec"])) // a["hop_length"]
    res = {"n_clips": len(df), "row_order_matches_manifest": True}

    specs = {
        "logmel": (len(df), a["n_mels"], n_frames_t),
        "video_frames": (len(df), cfg_v["num_frames"], cfg_v["embedding_dim"]),
        "video_mean": (len(df), cfg_v["embedding_dim"]),
    }
    for key, shape in specs.items():
        path = fdir / f"{dataset}_{key}.npy"
        arr = np.load(path, mmap_mode="r")
        x = np.asarray(arr, dtype=np.float32)
        assert arr.dtype == np.float16, f"{key}: dtype {arr.dtype}"
        assert arr.shape == shape, f"{key}: shape {arr.shape} != {shape}"
        assert np.isfinite(x).all(), f"{key}: NaN/Inf found"
        per_row_std = x.reshape(len(x), -1).std(axis=1)
        res[key] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "min": round(float(x.min()), 3),
            "max": round(float(x.max()), 3),
            "mean": round(float(x.mean()), 3),
            "n_constant_rows": int((per_row_std < 1e-6).sum()),
            # Constant rows = silent/empty source media. Kept (not dropped) so that all modalities
            # share the identical clip set and folds; documented as a known data issue.
            "constant_row_clip_ids": df["clip_id"].values[per_row_std < 1e-6].tolist(),
        }
    return res


def plot_examples(dataset: str, cfg) -> None:
    fdir = resolve_path(cfg["paths"]["features_dir"])
    df = load_manifest(dataset)
    mels = np.load(fdir / f"{dataset}_logmel.npy", mmap_mode="r")
    classes = cfg["common_emotions"]
    # one clip per emotion, same speaker if possible
    spk = df.groupby("speaker_id")["label"].nunique().idxmax()
    picks = [df[(df.speaker_id == spk) & (df.label == c)].index[0] for c in classes]

    fig, axes = plt.subplots(2, 3, figsize=(14, 6), constrained_layout=True)
    for ax, i, c in zip(axes.flat, picks, classes):
        im = ax.imshow(np.asarray(mels[i], dtype=np.float32), origin="lower", aspect="auto", cmap="magma", vmin=-100, vmax=20)
        ax.set_title(f"{c}  ({df.clip_id[i]})", fontsize=9)
        ax.set_xlabel("frame (16 ms hop)")
        ax.set_ylabel("Mel band")
    fig.colorbar(im, ax=axes, label="dB")
    fig.suptitle(f"{dataset}: 64-band log-Mel (3 s, 16 kHz) — speaker {spk}")
    out = PROJECT_ROOT / "reports" / "figures" / f"step3_{dataset}_logmel_examples.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)

    v = cfg["video"]
    fig, axes = plt.subplots(len(classes), v["num_frames"], figsize=(2 * v["num_frames"], 2 * len(classes)))
    for r, (i, c) in enumerate(zip(picks, classes)):
        frames = sample_frames(str(RAW_ROOT / df.video_path[i]), v["num_frames"], v["image_size"])
        for t in range(v["num_frames"]):
            axes[r, t].imshow(frames[t])
            axes[r, t].axis("off")
        axes[r, 0].set_title(c, fontsize=9, loc="left")
    fig.suptitle(f"{dataset}: 5 evenly spaced 224x224 frames per clip")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "reports" / "figures" / f"step3_{dataset}_frames_examples.png", dpi=90)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    report = {}
    for ds in ["ravdess", "crema_d"]:
        fdir = resolve_path(cfg["paths"]["features_dir"])
        if not (fdir / f"{ds}_video_mean.npy").exists():
            print(f"[{ds}] caches not complete yet — skipped")
            continue
        report[ds] = validate(ds, cfg)
        plot_examples(ds, cfg)
        print(f"[{ds}] OK: {json.dumps(report[ds], indent=2)}")
    (PROJECT_ROOT / "reports" / "step3_feature_validation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Step 1: Audit project structure, Python/MPS environment, and CREMA-D / RAVDESS dataset integrity."""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import librosa
import numpy as np
import torch

from config import PROJECT_ROOT, load_config, resolve_path


REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "librosa",
    "cv2",
    "pandas",
    "numpy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "scipy",
    "streamlit",
]


def check_environment() -> Dict[str, Any]:
    """Check hardware, disk space, Python packages, and PyTorch MPS acceleration."""
    disk = shutil.disk_usage(PROJECT_ROOT)
    pkgs: Dict[str, str] = {}
    missing: List[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            pkgs[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            missing.append(pkg)

    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    mps_smoke_ok = False
    if mps_available:
        try:
            x = torch.randn((16, 16), device="mps")
            y = (x @ x.T).cpu().numpy()
            mps_smoke_ok = bool(np.isfinite(y).all())
        except Exception:
            mps_smoke_ok = False

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "mps_built": mps_built,
        "mps_available": mps_available,
        "mps_smoke_test_ok": mps_smoke_ok,
        "packages": pkgs,
        "missing_packages": missing,
    }


def check_project_structure() -> Dict[str, Any]:
    """Verify expected directories and .gitignore rules."""
    expected_dirs = [
        "src",
        "app",
        "configs",
        "data/raw",
        "data/processed",
        "artifacts/features",
        "artifacts/models",
        "artifacts/predictions",
        "reports/figures",
        "reports/tables",
    ]
    dir_status = {d: (PROJECT_ROOT / d).is_dir() for d in expected_dirs}

    gitignore_path = PROJECT_ROOT / ".gitignore"
    gitignore_ok = False
    required_ignore_entries = ["data/", "artifacts/", "reports/", ".venv/"]
    missing_ignore = []
    if gitignore_path.exists():
        lines = [line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()]
        missing_ignore = [entry for entry in required_ignore_entries if entry not in lines]
        gitignore_ok = len(missing_ignore) == 0

    return {
        "project_root": str(PROJECT_ROOT),
        "directories": dir_status,
        "all_directories_present": all(dir_status.values()),
        "gitignore_exists": gitignore_path.exists(),
        "gitignore_safe": gitignore_ok,
        "missing_gitignore_entries": missing_ignore,
    }


def probe_audio_video(audio_path: Path, video_path: Path) -> Dict[str, Any]:
    """Test decoding a single audio file and a single video file."""
    audio_info: Dict[str, Any] = {"path": str(audio_path), "ok": False}
    try:
        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        audio_info.update(
            {
                "ok": True,
                "sr": int(sr),
                "num_samples": int(len(y)),
                "duration_sec": round(len(y) / sr, 3),
                "finite": bool(np.isfinite(y).all()),
            }
        )
    except Exception as exc:
        audio_info["error"] = str(exc)

    video_info: Dict[str, Any] = {"path": str(video_path), "ok": False}
    try:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        ret, frame = cap.read()
        cap.release()
        video_info.update(
            {
                "ok": bool(ret and frame is not None),
                "frame_count": frame_count,
                "fps": round(fps, 2),
                "frame_shape": list(frame.shape) if frame is not None else None,
            }
        )
    except Exception as exc:
        video_info["error"] = str(exc)

    return {"audio_probe": audio_info, "video_probe": video_info}


def audit_cremad(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Audit CREMA-D raw audio, video, speaker count, and rater response CSVs."""
    root = resolve_path(cfg["paths"]["cremad_raw"])
    emo_map = cfg["cremad_emotion_map"]

    audio_dir = root / "AudioWAV"
    video_dir = root / "VideoFlash"
    finished_csv = root / "finishedResponses.csv"
    processed_dir = root / "processedResults"

    wav_files = sorted(audio_dir.glob("*.wav")) if audio_dir.is_dir() else []
    flv_files = sorted(video_dir.glob("*.flv")) if video_dir.is_dir() else []

    wav_stems = {p.stem for p in wav_files}
    flv_stems = {p.stem for p in flv_files}
    paired_stems = sorted(wav_stems & flv_stems)

    speakers = set()
    emotion_counts: Counter = Counter()
    unparsed = []
    for stem in paired_stems:
        parts = stem.split("_")
        if len(parts) == 4 and parts[2] in emo_map:
            speakers.add(parts[0])
            emotion_counts[emo_map[parts[2]]] += 1
        else:
            unparsed.append(stem)

    processed_files = sorted(p.name for p in processed_dir.iterdir() if p.is_file()) if processed_dir.is_dir() else []

    probe = (
        probe_audio_video(audio_dir / f"{paired_stems[0]}.wav", video_dir / f"{paired_stems[0]}.flv")
        if paired_stems
        else {}
    )

    return {
        "root": str(root),
        "resolved_root": str(root.resolve()),
        "wav_count": len(wav_files),
        "flv_count": len(flv_files),
        "paired_count": len(paired_stems),
        "wav_only_count": len(wav_stems - flv_stems),
        "flv_only_count": len(flv_stems - wav_stems),
        "unique_speakers": len(speakers),
        "emotion_counts": dict(sorted(emotion_counts.items())),
        "unparsed_count": len(unparsed),
        "finished_responses_exists": finished_csv.is_file(),
        "processed_results_files": processed_files,
        "expected_checks": {
            "wav_7442": len(wav_files) == 7442,
            "flv_7442": len(flv_files) == 7442,
            "paired_7442": len(paired_stems) == 7442,
            "speakers_91": len(speakers) == 91,
            "finished_responses_csv": finished_csv.is_file(),
        },
        "sample_probe": probe,
    }


def parse_ravdess_stem(stem: str) -> Dict[str, str] | None:
    """Parse 7-part RAVDESS filename stem: MM-VC-EE-II-SS-RR-AA."""
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    return {
        "modality": parts[0],
        "channel": parts[1],
        "emotion_code": parts[2],
        "intensity": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor": parts[6],
    }


def audit_ravdess(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Audit RAVDESS Speech (channel 01) common-6-emotion audio & video files."""
    root = resolve_path(cfg["paths"]["ravdess_raw"])
    emo_map = cfg["ravdess_emotion_map"]
    allowed_channel = cfg["ravdess_allowed_channel"]

    subdirs = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []

    audio_dir = root / "Audio_Speech"
    video_dir = root / "Video_Speech"

    all_wavs = sorted(audio_dir.rglob("*.wav")) if audio_dir.is_dir() else []
    all_mp4s = sorted(video_dir.rglob("*.mp4")) if video_dir.is_dir() else []

    # RAVDESS filename modality code differs:
    # 03 = audio-only (.wav), 01 = full-AV (.mp4), 02 = video-only (.mp4)
    # Match audio and video by the canonical clip key: VC-EE-II-SS-RR-AA (parts[1:])
    wav_by_key: Dict[str, Path] = {}
    for p in all_wavs:
        meta = parse_ravdess_stem(p.stem)
        if not meta:
            continue
        if meta["channel"] == allowed_channel and meta["emotion_code"] in emo_map:
            key = "-".join(p.stem.split("-")[1:])
            wav_by_key[key] = p

    mp4_by_key: Dict[str, Path] = {}
    mp4_modalities = Counter()
    for p in all_mp4s:
        meta = parse_ravdess_stem(p.stem)
        if not meta:
            continue
        mp4_modalities[meta["modality"]] += 1
        # Keep Speech channel (01) and common 6 emotions; prefer full-AV (01) if both 01 & 02 exist
        if meta["channel"] == allowed_channel and meta["emotion_code"] in emo_map:
            key = "-".join(p.stem.split("-")[1:])
            if key not in mp4_by_key or meta["modality"] == "01":
                mp4_by_key[key] = p

    paired_keys = sorted(set(wav_by_key) & set(mp4_by_key))
    speakers = set()
    emotion_counts: Counter = Counter()
    for key in paired_keys:
        parts = key.split("-")
        # key = VC-EE-II-SS-RR-AA
        emo_code = parts[1]
        actor = parts[5]
        speakers.add(actor)
        emotion_counts[emo_map[emo_code]] += 1

    probe = (
        probe_audio_video(wav_by_key[paired_keys[0]], mp4_by_key[paired_keys[0]])
        if paired_keys
        else {}
    )

    return {
        "root": str(root),
        "resolved_root": str(root.resolve()),
        "subdirs": subdirs,
        "total_wav_in_audio_speech": len(all_wavs),
        "total_mp4_in_video_speech": len(all_mp4s),
        "mp4_modality_codes": dict(sorted(mp4_modalities.items())),
        "filtered_wav_count": len(wav_by_key),
        "filtered_mp4_count": len(mp4_by_key),
        "paired_count": len(paired_keys),
        "wav_only_count": len(set(wav_by_key) - set(mp4_by_key)),
        "mp4_only_count": len(set(mp4_by_key) - set(wav_by_key)),
        "unique_speakers": len(speakers),
        "emotion_counts": dict(sorted(emotion_counts.items())),
        "expected_checks": {
            "filtered_wav_1056": len(wav_by_key) == 1056,
            "filtered_mp4_1056": len(mp4_by_key) == 1056,
            "paired_1056": len(paired_keys) == 1056,
            "speakers_24": len(speakers) == 24,
        },
        "sample_probe": probe,
    }


def main() -> None:
    cfg = load_config()
    report = {
        "environment": check_environment(),
        "structure": check_project_structure(),
        "crema_d": audit_cremad(cfg),
        "ravdess": audit_ravdess(cfg),
    }

    out_path = PROJECT_ROOT / "reports" / "step1_audit_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Build clean, paired (audio + video) metadata manifests for CREMA-D and RAVDESS.

Paths inside manifests are stored RELATIVE to ``data/raw`` so the project is portable;
raw media is never copied or duplicated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from config import load_config, resolve_path

RAW_ROOT_KEY = "data/raw"


def build_cremad_manifest(cfg: Dict[str, Any]) -> pd.DataFrame:
    """CREMA-D filename: ActorID_Sentence_Emotion_Level  (e.g. 1001_DFA_ANG_XX)."""
    raw_root = resolve_path(RAW_ROOT_KEY)
    root = resolve_path(cfg["paths"]["cremad_raw"])
    emo_map = cfg["cremad_emotion_map"]
    classes = cfg["common_emotions"]

    demo = pd.read_csv(root / "VideoDemographics.csv")
    demo["ActorID"] = demo["ActorID"].astype(str)
    demo = demo.set_index("ActorID")

    rows = []
    for wav in sorted((root / "AudioWAV").glob("*.wav")):
        flv = root / "VideoFlash" / f"{wav.stem}.flv"
        if not flv.is_file():
            continue
        actor, sentence, emo, level = wav.stem.split("_")
        if emo not in emo_map:
            continue
        label = emo_map[emo]
        rows.append(
            {
                "dataset": "crema_d",
                "clip_id": wav.stem,
                "speaker_id": f"cremad_{actor}",
                "label": label,
                "label_idx": classes.index(label),
                "sentence": sentence,
                "intensity": level,
                "sex": demo.loc[actor, "Sex"] if actor in demo.index else "Unknown",
                "audio_path": str(wav.relative_to(raw_root)),
                "video_path": str(flv.relative_to(raw_root)),
            }
        )
    return pd.DataFrame(rows)


RAVDESS_INTENSITY = {"01": "normal", "02": "strong"}
RAVDESS_STATEMENT = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}


def build_ravdess_manifest(cfg: Dict[str, Any]) -> pd.DataFrame:
    """RAVDESS filename: MM-VC-EE-II-SS-RR-AA. Keep Speech channel (01) & common 6 emotions."""
    raw_root = resolve_path(RAW_ROOT_KEY)
    root = resolve_path(cfg["paths"]["ravdess_raw"])
    emo_map = cfg["ravdess_emotion_map"]
    classes = cfg["common_emotions"]
    channel = cfg["ravdess_allowed_channel"]

    videos = {}
    for mp4 in (root / "Video_Speech").rglob("*.mp4"):
        parts = mp4.stem.split("-")
        if len(parts) == 7 and parts[0] == "01":  # full audio-visual
            videos["-".join(parts[1:])] = mp4

    rows = []
    for wav in sorted((root / "Audio_Speech").rglob("*.wav")):
        parts = wav.stem.split("-")
        if len(parts) != 7:
            continue
        _, vc, emo, inten, stmt, rep, actor = parts
        if vc != channel or emo not in emo_map:
            continue
        key = "-".join(parts[1:])
        if key not in videos:
            continue
        label = emo_map[emo]
        rows.append(
            {
                "dataset": "ravdess",
                "clip_id": key,
                "speaker_id": f"ravdess_{actor}",
                "label": label,
                "label_idx": classes.index(label),
                "sentence": stmt,
                "intensity": RAVDESS_INTENSITY.get(inten, inten),
                "sex": "Male" if int(actor) % 2 == 1 else "Female",
                "audio_path": str(wav.relative_to(raw_root)),
                "video_path": str(videos[key].relative_to(raw_root)),
            }
        )
    return pd.DataFrame(rows)

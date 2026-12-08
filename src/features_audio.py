"""Audio front-end: 16 kHz mono, fixed 3 s (pad/trim), 64-band log-Mel spectrogram (dB).

No normalisation is applied here on purpose: mean/std are computed later from the
TRAINING speakers of each fold only (zero leakage).
"""

from __future__ import annotations

from typing import Any, Dict

import librosa
import numpy as np


def load_fixed_length(path: str, sr: int, duration_sec: float) -> np.ndarray:
    """Load mono audio at ``sr`` and centre-trim or right-zero-pad to exactly ``duration_sec``."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    target = int(round(sr * duration_sec))
    if len(y) >= target:
        start = (len(y) - target) // 2  # centre crop keeps the voiced middle of long clips
        y = y[start : start + target]
    else:
        y = np.pad(y, (0, target - len(y)))
    return y.astype(np.float32)


def waveform_to_logmel(y: np.ndarray, acfg: Dict[str, Any]) -> np.ndarray:
    """Return log-Mel spectrogram in dB, shape (n_mels, n_frames)."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=acfg["sample_rate"],
        n_fft=acfg["n_fft"],
        hop_length=acfg["hop_length"],
        n_mels=acfg["n_mels"],
        fmin=acfg["fmin"],
        fmax=acfg["fmax"],
        power=2.0,
    )
    # Absolute reference (ref=1.0) preserves loudness cues; floor at -100 dB for silence/padding
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None).clip(min=-100.0).astype(np.float32)


def extract_logmel(path: str, acfg: Dict[str, Any]) -> np.ndarray:
    y = load_fixed_length(path, acfg["sample_rate"], acfg["duration_sec"])
    return waveform_to_logmel(y, acfg)

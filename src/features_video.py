"""Video front-end: 5 evenly spaced RGB frames (224x224) -> frozen ImageNet MobileNetV3-Small
-> 576-d global-average-pooled embedding per frame. The classifier later uses the mean over frames.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_all_frames(path: str) -> List[np.ndarray]:
    """Decode every frame sequentially (robust for .flv whose frame-count metadata is unreliable)."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def resize_center_crop(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize shorter side to ``size`` (keeps aspect ratio, no face distortion) then centre-crop."""
    h, w = frame_bgr.shape[:2]
    scale = size / min(h, w)
    nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (nh - size) // 2, (nw - size) // 2
    crop = resized[top : top + size, left : left + size]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def sample_frames(path: str, num_frames: int, size: int) -> np.ndarray:
    """Return uint8 array (num_frames, size, size, 3) of evenly spaced frames."""
    frames = read_all_frames(path)
    if not frames:
        raise RuntimeError(f"No frames decoded: {path}")
    # Evenly spaced indices strictly inside the clip (avoid first/last transition frames)
    idx = np.linspace(0, len(frames) - 1, num_frames + 2)[1:-1].round().astype(int)
    return np.stack([resize_center_crop(frames[i], size) for i in idx])


def frames_to_tensor(frames_uint8: np.ndarray) -> torch.Tensor:
    """(T,H,W,3) uint8 -> (T,3,H,W) float32 ImageNet-normalised."""
    x = frames_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class FrozenMobileNetV3Small(nn.Module):
    """ImageNet-pretrained MobileNetV3-Small trunk + global average pool -> 576-d. All weights frozen."""

    def __init__(self) -> None:
        super().__init__()
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)

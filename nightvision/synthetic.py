"""Synthetic low-light test scenes with pixel-exact ground truth.

Real night footage has no ground truth, so these scenes are used to measure
the pipeline. Three kinds mirror the footage types the algorithm is meant for:

- "wildlife": a small, slow, low-contrast object
- "human":    a larger, faster, higher-contrast object
- "static":   no moving object at all (anything detected is a false alarm)
"""
from __future__ import annotations

import cv2
import numpy as np

SCENES = {
    "wildlife": dict(obj=(18, 28), speed=1.5, contrast=14.0),
    "human": dict(obj=(60, 26), speed=4.0, contrast=28.0),
    "static": None,
}
NOISE_SIGMA = 5.0


def make_scene(kind: str, n_frames: int = 60, size: tuple[int, int] = (240, 320), seed: int = 0):
    """Return (frames, masks): lists of BGR uint8 frames and 0/255 object masks."""
    cfg = SCENES[kind]
    rng = np.random.default_rng(seed)
    h, w = size

    # dark background with slow brightness variation
    bg = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 12)
    bg = 22 + 10 * bg / (np.abs(bg).max() + 1e-6)

    if cfg:
        oh, ow = cfg["obj"]
        texture = rng.normal(0, 6, (oh, ow)).astype(np.float32)
        y0 = int(rng.integers(20, h - oh - 20))

    frames, masks = [], []
    for t in range(n_frames):
        img = bg.copy()
        mask = np.zeros((h, w), np.uint8)
        if cfg:
            x = int(10 + cfg["speed"] * t) % (w - ow)
            y = y0 + int(4 * np.sin(t / 6))
            img[y:y + oh, x:x + ow] += cfg["contrast"] + texture
            mask[y:y + oh, x:x + ow] = 255
        img += rng.normal(0, NOISE_SIGMA, (h, w))          # sensor noise
        gray = np.clip(img, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        masks.append(mask)
    return frames, masks

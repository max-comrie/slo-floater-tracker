from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SyntheticSequence:
    frames: list[np.ndarray]
    masks: list[np.ndarray]


def generate_sequence(
    frame_count: int = 80,
    size: int = 256,
    object_count: int = 4,
    seed: int = 7,
) -> SyntheticSequence:
    """Generate a synthetic grayscale sequence with small drifting objects."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    center = size / 2
    radius = size * 0.45
    retina = ((xx - center) ** 2 + (yy - center) ** 2) < radius**2

    base = np.zeros((size, size), dtype=np.float32)
    base[retina] = 80 + 35 * np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * (size * 0.22) ** 2))[retina]
    for _ in range(12):
        x1, y1 = rng.integers(size * 0.2, size * 0.8, size=2)
        x2, y2 = rng.integers(size * 0.2, size * 0.8, size=2)
        cv2.line(base, (int(x1), int(y1)), (int(x2), int(y2)), color=float(rng.uniform(25, 55)), thickness=2)

    positions = rng.uniform(size * 0.25, size * 0.75, size=(object_count, 2))
    velocities = rng.uniform(-0.8, 0.8, size=(object_count, 2))
    radii = rng.uniform(3.0, 6.5, size=object_count)

    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for frame_idx in range(frame_count):
        frame = base.copy()
        mask = np.zeros((size, size), dtype=np.uint8)
        jitter = rng.normal(0, 1.2, size=(object_count, 2))

        for obj_idx in range(object_count):
            yx = positions[obj_idx] + frame_idx * velocities[obj_idx] + jitter[obj_idx]
            y, x = int(yx[0]), int(yx[1])
            if 0 <= y < size and 0 <= x < size:
                cv2.circle(mask, (x, y), int(radii[obj_idx]), 255, -1)
                cv2.circle(frame, (x, y), int(radii[obj_idx]), color=25, thickness=-1)

        noise = rng.normal(0, 4.0, size=(size, size))
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        frames.append(frame)
        masks.append(mask)

    return SyntheticSequence(frames=frames, masks=masks)

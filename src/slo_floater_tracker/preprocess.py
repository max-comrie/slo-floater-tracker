from __future__ import annotations

import cv2
import numpy as np


def normalize_contrast(frame: np.ndarray) -> np.ndarray:
    """Normalize contrast using CLAHE for local grayscale detail."""
    if frame.ndim != 2:
        raise ValueError("normalize_contrast expects a single-channel grayscale frame")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(frame.astype(np.uint8))


def estimate_background(frames: list[np.ndarray]) -> np.ndarray:
    """Estimate static background with a median image."""
    if not frames:
        raise ValueError("at least one frame is required")
    stack = np.stack([f.astype(np.float32) for f in frames], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def foreground_difference(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Highlight dark moving objects against a static background."""
    if frame.shape != background.shape:
        raise ValueError("frame and background must have the same shape")
    return cv2.absdiff(background, frame)

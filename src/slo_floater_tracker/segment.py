from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    centroid: tuple[float, float]
    area: int
    bbox: tuple[int, int, int, int]


def segment_candidates(diff: np.ndarray, threshold: int = 32, min_area: int = 20) -> tuple[np.ndarray, list[Detection]]:
    """Threshold a foreground image and return connected-component detections."""
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    detections: list[Detection] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label]
        cleaned[labels == label] = 255
        detections.append(Detection(centroid=(float(cx), float(cy)), area=area, bbox=(x, y, w, h)))

    return cleaned, detections

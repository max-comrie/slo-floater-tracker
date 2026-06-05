from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .segment import Detection


@dataclass
class Track:
    track_id: int
    points: list[tuple[int, float, float]] = field(default_factory=list)
    missed: int = 0

    @property
    def last_xy(self) -> tuple[float, float]:
        _, x, y = self.points[-1]
        return x, y


class CentroidTracker:
    """Small nearest-neighbor tracker for demo detections."""

    def __init__(self, max_distance: float = 20.0, max_missed: int = 5) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def update(self, frame_idx: int, detections: list[Detection]) -> dict[int, Track]:
        unmatched = set(range(len(detections)))

        for track in list(self.tracks.values()):
            if not unmatched:
                track.missed += 1
                continue
            distances = []
            tx, ty = track.last_xy
            for det_idx in unmatched:
                cx, cy = detections[det_idx].centroid
                distances.append((float(np.hypot(cx - tx, cy - ty)), det_idx))
            distance, det_idx = min(distances)
            if distance <= self.max_distance:
                cx, cy = detections[det_idx].centroid
                track.points.append((frame_idx, cx, cy))
                track.missed = 0
                unmatched.remove(det_idx)
            else:
                track.missed += 1

        for det_idx in unmatched:
            cx, cy = detections[det_idx].centroid
            self.tracks[self._next_id] = Track(track_id=self._next_id, points=[(frame_idx, cx, cy)])
            self._next_id += 1

        self.tracks = {tid: track for tid, track in self.tracks.items() if track.missed <= self.max_missed}
        return self.tracks

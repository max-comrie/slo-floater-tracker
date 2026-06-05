from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from .metrics import dice, iou
from .preprocess import estimate_background, foreground_difference, normalize_contrast
from .segment import segment_candidates
from .synthetic import generate_sequence
from .track import CentroidTracker


def run_demo(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    masks_dir = out_dir / "masks"
    frames_dir.mkdir(exist_ok=True)
    masks_dir.mkdir(exist_ok=True)

    sequence = generate_sequence()
    normalized = [normalize_contrast(frame) for frame in sequence.frames]
    background = estimate_background(normalized)
    tracker = CentroidTracker()

    rows = []
    scores = []
    for frame_idx, (frame, truth) in enumerate(zip(normalized, sequence.masks)):
        diff = foreground_difference(frame, background)
        pred_mask, detections = segment_candidates(diff)
        tracks = tracker.update(frame_idx, detections)

        cv2.imwrite(str(frames_dir / f"frame_{frame_idx:04d}.png"), frame)
        cv2.imwrite(str(masks_dir / f"mask_{frame_idx:04d}.png"), pred_mask)

        scores.append({"frame": frame_idx, "iou": iou(pred_mask, truth), "dice": dice(pred_mask, truth)})
        for track_id, track in tracks.items():
            if track.points and track.points[-1][0] == frame_idx:
                _, x, y = track.points[-1]
                rows.append({"frame": frame_idx, "track_id": track_id, "x": round(x, 2), "y": round(y, 2)})

    pd.DataFrame(rows).to_csv(out_dir / "tracks.csv", index=False)
    pd.DataFrame(scores).to_csv(out_dir / "metrics.csv", index=False)
    print(f"Wrote demo outputs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sanitized synthetic SLO floater-tracking demo.")
    parser.add_argument("--out", default="outputs/demo", help="Output directory for generated demo artifacts.")
    args = parser.parse_args()
    run_demo(Path(args.out))


if __name__ == "__main__":
    main()

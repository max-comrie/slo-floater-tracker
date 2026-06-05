# SLO Floater Tracker

Sanitized portfolio implementation of a video-frame analysis pipeline for detecting and tracking small moving objects in grayscale eye-imaging style sequences.

This repository is intentionally **demo-only**:

- No clinical, patient, proprietary, or partner-provided data is included.
- No private presentation materials or evaluation outputs are included.
- The demo uses synthetic grayscale frames generated locally.
- The code is a clean public implementation for portfolio purposes, not a dump of private coursework data or history.

## What It Does

The pipeline demonstrates the core workflow:

1. Generate or load grayscale frames.
2. Apply contrast normalization and background subtraction.
3. Segment candidate moving objects.
4. Track detections across frames with centroid matching.
5. Evaluate predicted masks with IoU and Dice metrics.

## Repository Structure

```text
src/slo_floater_tracker/
  synthetic.py      synthetic demo-frame generation
  preprocess.py     contrast normalization and background subtraction
  segment.py        thresholding and connected-component extraction
  track.py          centroid tracker
  metrics.py        IoU and Dice helpers
  demo.py           end-to-end runnable demo
```

## Quickstart

```bash
pip install -r requirements.txt
python -m slo_floater_tracker.demo --out outputs/demo
```

The demo writes generated frames, predicted masks, and a `tracks.csv` file under `outputs/demo`.

## Notes

This project is meant to show applied computer vision, data validation, and pipeline thinking. It is not medical software and should not be used for diagnosis, treatment, or clinical decision-making.

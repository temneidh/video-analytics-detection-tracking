# Pipeline Walkthrough

## 1. Data Selection

Use the included synthetic benchmark for local smoke testing and measurable evaluation:

- `traffic_crossing`: multi-class crossing scene for line crossing and count analytics.
- `dwell_and_edge_cases`: stationary/dwell and partial-object events.
- `occlusion_and_counting`: overlapping objects and counting stress case.

Use real benchmark data for stronger external evaluation:

- MOT17 for person tracking.
- BDD100K or Kaggle BDD tracking subset for driving video.
- UA-DETRAC for fixed traffic cameras and vehicle counting.

Run `scripts/generate_synthetic_benchmark.py` to create local benchmark videos and `scripts/inspect_data.py` to verify which datasets are present locally.

## 2. Annotation Layer

The project exports predictions in two standard formats:

- COCO-style detection JSON: `annotations_coco.json`
- MOTChallenge tracking text: `tracks_mot.txt`

These exports make it possible to compare against real ground truth later without changing the web app or analytics layer.

## 3. Detection Layer

Detector options:

- YOLO pretrained COCO via `ultralytics`.
- OpenCV hybrid fallback for no-model local demos.
- Motion foreground for fixed-camera video.
- Color/saliency and edge contour detection for simple images.

YOLO is optional because model download and package install may be too heavy for a quick demo machine.

## 4. Tracking Layer

Tracker options:

- ByteTrack when YOLO and `ultralytics` are available.
- Centroid tracker fallback for CPU-only, no-extra-package runs.

Both trackers feed the same event and export schema.

## 5. Event Analytics

The `EventAnalyzer` produces:

- Unique object count.
- Line-crossing events and direction counts.
- Dwell time per track.
- Stationary-object event candidates.
- Partial edge-object warnings for occlusion/entering/exiting frame.

## 6. Metrics

Always available:

- Processing FPS.
- Total detections.
- Unique tracks.
- Average active tracks.
- Event counts.

Available on synthetic benchmark or real ground truth:

- Precision.
- Recall.
- F1.
- AP@0.5.
- Mean absolute count error.

Still requires real tracking labels:

- MOTA/ID switches.

## 7. Web Demo

The Flask app is a portfolio dashboard for:

- Uploading input.
- Selecting detector/tracker.
- Running the pipeline.
- Reviewing annotated media and heatmap.
- Downloading CSV, JSON, COCO, and MOT artifacts.

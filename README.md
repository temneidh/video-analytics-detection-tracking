# Real-Time Video Analytics: Detection + Tracking

Author: Tran Dao Van Tien - GitHub [@temneidh](https://github.com/temneidh)

A local computer vision project for detecting people/vehicles/objects in video, assigning track IDs, and exporting event analytics such as count, dwell time, line crossing, and edge-case alerts.

## Project Status

- Portfolio-ready student project with detector/tracker pipeline, benchmark scenes, event analytics, export formats, tests, docs, and Flask dashboard.
- Uses pretrained YOLO for the deep-learning detector path and OpenCV fallback for CPU-only reproducibility.
- The repo does not commit YOLO weight files; they are downloaded/loaded locally as runtime artifacts.

## Goal

The project follows a tracking-by-detection workflow:

```text
Input video/image
-> detector (YOLO pretrained COCO or OpenCV fallback)
-> tracker (ByteTrack with YOLO or centroid fallback)
-> event analytics (count, dwell time, line crossing, anomaly/edge cases)
-> metrics and exports
-> web dashboard
```

It runs without API keys. The default OpenCV benchmark mode runs on CPU. YOLO/ByteTrack can be enabled with `requirements-yolo.txt`; this machine has been verified with `yolo11n.pt` on CPU.

## Data

The repository now includes two local data paths:

- `data/synthetic_benchmark/`: generated video analytics benchmark with three scenes and frame-level ground-truth boxes.
- `data/yolo_demo/`: real-image YOLO demo asset generated from Ultralytics bundled `bus.jpg`.

Real benchmark datasets can still be downloaded separately for stronger external evaluation:

| Dataset | Why it fits | Scale | Suggested local folder |
| --- | --- | --- | --- |
| Synthetic Video Analytics Benchmark | Controlled local detection/tracking/event evaluation | 3 generated scenes with GT | `data/synthetic_benchmark/` |
| YOLO Demo Asset | YOLO/ByteTrack smoke test on real people/bus image/video | 1 image + 1 generated pan video | `data/yolo_demo/` |
| MOT17 | Person multi-object tracking benchmark | 7 train + 7 test sequences | `data/mot17/` |
| BDD100K | Driving videos for vehicle/person detection and tracking | 100K driving videos | `data/bdd100k/` |
| UA-DETRAC | Fixed traffic camera vehicle tracking | 100 sequences, 140K+ frames | `data/ua_detrac/` |
| Kaggle BDD Tracking Subset | Practical laptop-friendly tracking subset | 1,000 videos | `data/kaggle_bdd_tracking/` |

Check local data inventory:

```powershell
$py="C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $py scripts\inspect_data.py
```

## Annotation And Export

The pipeline writes annotation-style artifacts for every run:

- `annotations_coco.json` - COCO-style detection export.
- `tracks_mot.txt` - MOTChallenge-style tracking export.
- `detections.csv` - per-frame box, class, confidence, track ID.
- `track_summary.csv` - dwell time, first/last frame, visible frames, line-crossing flag.
- `events.csv` - line crossing, stationary object, and partial edge-object events.
- `metrics.json` - FPS, total detections, unique tracks, event counts.

Precision, recall, F1, AP@0.5, and count error are available on the included synthetic benchmark. MOT/BDD/UA-DETRAC are still recommended for real-world benchmark scores.

## Quick Start

```powershell
cd "C:\Users\Admin\Desktop\CV xin viec\project_2_video_analytics"
$py="C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $py -m pip install -r requirements.txt
& $py scripts\generate_synthetic_benchmark.py --frames 160
& $py smoke_test.py
$env:PORT=8042; & $py app.py
```

Open:

```text
http://127.0.0.1:8042
```

## Optional YOLO + ByteTrack

```powershell
& $py -m pip install -r requirements-yolo.txt
& $py scripts\prepare_yolo_demo_asset.py
& $py scripts\run_pipeline.py data\yolo_demo\bus.jpg --detector yolo --yolo-model yolo11n.pt --run-name yolo_bus_image
& $py scripts\run_pipeline.py data\sample_traffic.mp4 --detector yolo --tracker bytetrack --yolo-model yolo11n.pt
```

If `ultralytics` is not installed, the web app clearly falls back to OpenCV hybrid detection instead of falsely reporting YOLO.

Verified local YOLO/ByteTrack run on CPU:

- Input: `data/yolo_demo/urban_bus_pan.mp4`
- Model: `yolo11n.pt`
- Detector runtime: `yolo`
- Tracker runtime: `bytetrack`
- Frames: 60
- Unique tracks: 5
- Total detections: 293
- Processing FPS: 6.26

## Command-Line Pipeline

```powershell
& $py scripts\run_pipeline.py data\sample_traffic.mp4 --detector hybrid --tracker centroid --run-name demo_video
& $py scripts\run_pipeline.py data\sample_frame.jpg --detector hybrid --run-name demo_image
```

Run benchmark evaluation:

```powershell
& $py scripts\run_pipeline.py data\synthetic_benchmark\traffic_crossing.mp4 --detector hybrid --tracker centroid --min-area 220 --run-name traffic_eval
& $py scripts\evaluate_against_gt.py outputs\runs\traffic_eval\detections.csv data\synthetic_benchmark\traffic_crossing_gt.csv --out-json outputs\runs\traffic_eval\evaluation.json --out-md outputs\runs\traffic_eval\evaluation_report.md
```

## Web App

- Upload video/image input.
- Select detector: YOLO, OpenCV hybrid, motion, color/saliency, edge.
- Select tracker: ByteTrack with YOLO or centroid fallback.
- Configure line position, YOLO confidence, minimum box area, and max frames.
- View annotated video/image and heatmap.
- Download CSV, JSON, COCO, and MOT exports.
- Inspect dataset plan and local dataset inventory.
- Generate one of three local benchmark scenes directly from the dashboard.

## File Structure

```text
project_2_video_analytics/
  app.py
  requirements.txt
  requirements-yolo.txt
  smoke_test.py
  data/
    README.md
  scripts/
    inspect_data.py
    generate_synthetic_benchmark.py
    prepare_yolo_demo_asset.py
    evaluate_against_gt.py
    run_pipeline.py
  src/
    annotations.py
    config.py
    data_catalog.py
    detectors.py
    evaluation.py
    events.py
    pipeline.py
    sample_video.py
    tracker.py
  static/
  templates/
  uploads/
  outputs/runs/
```

## Current Verification Snapshot

- Unit tests: 3/3 passed.
- Smoke test: passed for image + video.
- Synthetic OpenCV baseline on `traffic_crossing`: precision 0.2817, recall 0.5330, F1 0.3686, AP@0.5 0.1739, 51.72 FPS.
- YOLO image demo on `bus.jpg`: 5 detections.
- YOLO + ByteTrack video demo: 5 tracks, 293 detections, 1 line crossing, 6.26 FPS on CPU.

## Current Limitations

- OpenCV fallback does not classify object categories.
- ByteTrack requires YOLO through `ultralytics` and `lap`.
- Synthetic benchmark metrics are not a substitute for MOT/BDD/UA-DETRAC real-world benchmark scores.
- OpenCV fallback has lower precision because it intentionally uses simple contour/motion heuristics.
- Long videos are processed synchronously; async jobs would be the next production step.

## Roadmap

- Add converters for BDD100K JSON and MOT17 ground truth.
- Add evaluation script for mAP@0.5, precision, recall, MOTA-style tracking errors, and ID switches.
- Add ROI polygon counting and dwell-zone analytics.
- Add Streamlit/FastAPI variant for async long-video jobs.
- Add Docker packaging after the local workflow is stable.

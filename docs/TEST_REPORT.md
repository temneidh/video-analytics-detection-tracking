# Test Report

## Local Environment

- Python runtime: Codex bundled Python
- Core detector: OpenCV hybrid fallback
- Optional detector: Ultralytics YOLO with `yolo11n.pt`
- Optional tracker: ByteTrack through Ultralytics
- No API keys required

## Unit Tests

Command:

```powershell
$py="C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $py -m unittest discover -s tests
```

Result: **3/3 passed**

Covered:

- IoU-based precision/recall.
- AP@0.5 calculation.
- CSV-level video evaluation against ground truth.

## Smoke Test

Command:

```powershell
& $py smoke_test.py
```

Result: **passed**

Smoke artifacts:

- annotated video
- annotated image
- detections CSV
- events CSV
- track dwell summary CSV
- metrics JSON
- COCO-style annotation draft
- MOT tracking text

Smoke evaluation snapshot:

- Frames: 100
- Predictions: 562
- Ground-truth objects: 308
- Precision: 0.2740
- Recall: 0.5000
- F1: 0.3540
- AP@0.5: 0.1951
- Mean absolute count error/frame: 2.54

## Synthetic Benchmark Run

Command:

```powershell
& $py scripts\generate_synthetic_benchmark.py --frames 160
& $py scripts\run_pipeline.py data\synthetic_benchmark\traffic_crossing.mp4 --detector hybrid --tracker centroid --min-area 220 --run-name traffic_eval
& $py scripts\evaluate_against_gt.py outputs\runs\traffic_eval\detections.csv data\synthetic_benchmark\traffic_crossing_gt.csv --out-json outputs\runs\traffic_eval\evaluation.json --out-md outputs\runs\traffic_eval\evaluation_report.md
```

Result:

- Frames: 160
- Ground-truth objects: 621
- Predictions: 1175
- Precision: 0.2817
- Recall: 0.5330
- F1: 0.3686
- AP@0.5: 0.1739
- Processing FPS: 50.55

## YOLO + ByteTrack Verification

Commands:

```powershell
& $py -m pip install -r requirements-yolo.txt
& $py scripts\prepare_yolo_demo_asset.py
& $py scripts\run_pipeline.py data\yolo_demo\bus.jpg --detector yolo --yolo-model yolo11n.pt --run-name yolo_bus_image
& $py scripts\run_pipeline.py data\yolo_demo\urban_bus_pan.mp4 --detector yolo --tracker bytetrack --yolo-model yolo11n.pt --yolo-conf 0.25 --max-frames 60 --run-name yolo_bytetrack_bus
```

Verified video result:

- Detector runtime: `yolo`
- Tracker runtime: `bytetrack`
- Frames: 60
- Unique tracks: 5
- Total detections: 293
- Line crossings: 1
- Processing FPS: 6.26 on CPU

## Interpretation

The OpenCV path is a CPU-safe fallback and intentionally not presented as a strong detector. The portfolio value is the full video analytics pipeline: YOLO/ByteTrack integration, event logs, dwell time, line crossing, edge-case flags, COCO/MOT exports, and measurable evaluation on a controlled local benchmark.

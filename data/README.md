# Data Plan

The repository includes a generated synthetic benchmark so the demo runs locally and can be evaluated with ground truth. External benchmark datasets are listed separately because MOT/BDD/UA-DETRAC/Kaggle data can be large and may require account or license steps.

## Included Local Benchmark

Generate three deterministic scenes:

```powershell
python scripts\generate_synthetic_benchmark.py --frames 160
```

Outputs:

- `data/synthetic_benchmark/traffic_crossing.mp4`
- `data/synthetic_benchmark/dwell_and_edge_cases.mp4`
- `data/synthetic_benchmark/occlusion_and_counting.mp4`
- matching `*_gt.csv` files with `frame`, `track_id`, `class_name`, `x`, `y`, `w`, `h`, `occluded`, and `truncated` columns
- preview images and `manifest.json`

This benchmark verifies event logic, line crossing, dwell time, tracking exports, and detection metrics under controlled local scenes.

## External Dataset Options

| Dataset | Use case | Scale | Local path |
| --- | --- | --- | --- |
| Synthetic Video Analytics Benchmark | Local smoke/evaluation benchmark | 3 generated videos with GT | `data/synthetic_benchmark/` |
| MOT17 | Person tracking benchmark | 7 train + 7 test sequences | `data/mot17/` |
| BDD100K | Driving detection/tracking | 100K driving videos | `data/bdd100k/` |
| UA-DETRAC | Fixed traffic camera tracking | 100 sequences, 140K+ frames | `data/ua_detrac/` |
| Kaggle BDD Tracking Subset | Laptop-friendly tracking data | 1,000 driving videos | `data/kaggle_bdd_tracking/` |

## Annotation Formats

- Detection export: COCO-style JSON in `outputs/runs/<run_id>/annotations_coco.json`.
- Tracking export: MOTChallenge-style text in `outputs/runs/<run_id>/tracks_mot.txt`.
- Runtime detections: CSV in `outputs/runs/<run_id>/detections.csv`.
- Event analytics: CSV in `outputs/runs/<run_id>/events.csv`.
- Evaluation report: JSON/Markdown produced with `scripts/evaluate_against_gt.py`.

## Local Evaluation

```powershell
python scripts\run_pipeline.py data\synthetic_benchmark\traffic_crossing.mp4 --detector hybrid --tracker centroid --run-name traffic_eval
python scripts\evaluate_against_gt.py outputs\runs\traffic_eval\detections.csv data\synthetic_benchmark\traffic_crossing_gt.csv --out-json outputs\runs\traffic_eval\evaluation.json --out-md outputs\runs\traffic_eval\evaluation_report.md
```

## Local Inventory

Run:

```powershell
python scripts\inspect_data.py
```

The script reports whether benchmark folders exist and counts videos/images/annotation files.

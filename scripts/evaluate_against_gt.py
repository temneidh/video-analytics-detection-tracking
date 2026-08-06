from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_video_against_ground_truth, write_evaluation_json, write_evaluation_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detection CSV against frame-level ground truth.")
    parser.add_argument("detections_csv", type=Path)
    parser.add_argument("ground_truth_csv", type=Path)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--class-aware", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_video_against_ground_truth(
        args.detections_csv,
        args.ground_truth_csv,
        iou_threshold=args.iou,
        class_agnostic=not args.class_aware,
    )
    if args.out_json:
        write_evaluation_json(metrics, args.out_json)
    if args.out_md:
        write_evaluation_report(metrics, args.out_md)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

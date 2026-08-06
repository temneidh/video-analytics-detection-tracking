from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from src.pipeline import process_image, process_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection + tracking analytics on an image or video.")
    parser.add_argument("input", type=Path, help="Input image or video path")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--detector", choices=["yolo", "hybrid", "motion", "bright", "edge"], default="hybrid")
    parser.add_argument("--tracker", choices=["bytetrack", "centroid"], default="centroid")
    parser.add_argument("--min-area", type=int, default=280)
    parser.add_argument("--line-position", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--yolo-model", default="yolo11n.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional frame-level ground-truth CSV for evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suffix = args.input.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        result = process_video(
            args.input,
            run_name=args.run_name,
            detector=args.detector,
            tracker=args.tracker,
            min_area=args.min_area,
            line_position=args.line_position,
            max_frames=args.max_frames,
            yolo_model=args.yolo_model,
            yolo_conf=args.yolo_conf,
            ground_truth_csv=args.ground_truth,
        )
    elif suffix in IMAGE_EXTENSIONS:
        result = process_image(
            args.input,
            run_name=args.run_name,
            detector="hybrid" if args.detector == "motion" else args.detector,
            min_area=args.min_area,
            yolo_model=args.yolo_model,
            yolo_conf=args.yolo_conf,
        )
    else:
        raise SystemExit(f"Unsupported input extension: {suffix}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

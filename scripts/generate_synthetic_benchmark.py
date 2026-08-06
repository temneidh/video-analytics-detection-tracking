from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sample_video import generate_synthetic_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic video analytics benchmark clips with ground truth.")
    parser.add_argument("--frames", type=int, default=160)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_synthetic_benchmark(frames=args.frames)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

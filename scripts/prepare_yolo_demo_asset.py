from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "yolo_demo"


def _ultralytics_asset(name: str) -> Path:
    try:
        import ultralytics
    except ImportError as exc:
        raise SystemExit("Install requirements-yolo.txt first to use Ultralytics demo assets.") from exc
    asset = Path(ultralytics.__file__).resolve().parent / "assets" / name
    if not asset.exists():
        raise SystemExit(f"Could not find Ultralytics asset: {asset}")
    return asset


def create_pan_video(source_image: Path, output_video: Path, frames: int = 96, width: int = 960, height: int = 540) -> None:
    image = cv2.imread(str(source_image))
    if image is None:
        raise SystemExit(f"Could not read image: {source_image}")
    image = cv2.resize(image, (width, height))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter")
    for idx in range(frames):
        dx = int(np.sin(idx / 13) * 18)
        dy = int(np.cos(idx / 17) * 10)
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REFLECT)
        cv2.putText(frame, "YOLO/ByteTrack demo asset", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 3)
        cv2.putText(frame, "YOLO/ByteTrack demo asset", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bus = _ultralytics_asset("bus.jpg")
    image_out = DATA_DIR / "bus.jpg"
    video_out = DATA_DIR / "urban_bus_pan.mp4"
    shutil.copy2(bus, image_out)
    create_pan_video(image_out, video_out)
    manifest = {
        "source": "ultralytics.assets/bus.jpg",
        "image": str(image_out.relative_to(ROOT)).replace("\\", "/"),
        "video": str(video_out.relative_to(ROOT)).replace("\\", "/"),
        "note": "Demo asset derived from Ultralytics bundled bus.jpg for local YOLO/ByteTrack smoke testing.",
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

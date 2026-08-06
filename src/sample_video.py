from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic_benchmark"


def _repo_path(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


@dataclass(frozen=True)
class SyntheticBox:
    frame: int
    track_id: int
    class_id: int
    class_name: str
    x: int
    y: int
    w: int
    h: int
    occluded: bool = False
    truncated: bool = False

    def as_row(self, scene: str) -> dict:
        return {
            "scene": scene,
            "frame": self.frame,
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "occluded": int(self.occluded),
            "truncated": int(self.truncated),
        }


def _clip_box(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int, bool]:
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width - 1, x + w)
    y2 = min(height - 1, y + h)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1), (x1 != x or y1 != y or x2 != x + w or y2 != y + h)


def _draw_scene_background(frame: np.ndarray, scene: str, line_x: int) -> None:
    h, w = frame.shape[:2]
    frame[:] = (38, 44, 48)
    cv2.rectangle(frame, (0, h // 2 + 38), (w, h), (55, 58, 60), -1)
    cv2.rectangle(frame, (0, 0), (w, h // 2 + 38), (43, 57, 65), -1)
    for y in range(h // 2 + 78, h, 58):
        cv2.line(frame, (0, y), (w, y), (92, 95, 98), 2)
    for x in range(80, w, 150):
        cv2.line(frame, (x, h // 2 + 39), (x + 58, h // 2 + 39), (230, 210, 92), 3)
    cv2.line(frame, (line_x, 0), (line_x, h), (240, 240, 240), 2)
    cv2.putText(frame, f"{scene} | counting line", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 248, 255), 2)


def _draw_object(frame: np.ndarray, box: SyntheticBox) -> None:
    colors = {
        "person": (241, 121, 91),
        "car": (56, 189, 248),
        "truck": (74, 222, 128),
        "motorcycle": (250, 204, 21),
    }
    color = colors.get(box.class_name, (220, 220, 220))
    x, y, w, h = box.x, box.y, box.w, box.h
    if box.class_name == "person":
        cv2.circle(frame, (x + w // 2, y + 12), max(8, w // 3), color, -1)
        cv2.rectangle(frame, (x + 5, y + 24), (x + w - 5, y + h), color, -1)
    elif box.class_name == "motorcycle":
        cv2.circle(frame, (x + 18, y + h - 8), 10, (20, 20, 20), -1)
        cv2.circle(frame, (x + w - 18, y + h - 8), 10, (20, 20, 20), -1)
        cv2.rectangle(frame, (x + 10, y + 10), (x + w - 10, y + h - 10), color, -1)
    else:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        cv2.circle(frame, (x + 18, y + h - 4), 9, (18, 18, 18), -1)
        cv2.circle(frame, (x + w - 18, y + h - 4), 9, (18, 18, 18), -1)
    cv2.putText(frame, f"{box.class_name} #{box.track_id}", (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)


def _boxes_for_frame(scene: str, frame_idx: int, width: int, height: int) -> list[SyntheticBox]:
    boxes: list[SyntheticBox] = []
    if scene == "traffic_crossing":
        objects = [
            (1, "car", 2, -90 + frame_idx * 5, 360 + int(np.sin(frame_idx / 12) * 7), 96, 44),
            (2, "truck", 7, width + 60 - frame_idx * 4, 214, 128, 54),
            (3, "person", 0, 70 + frame_idx * 2, 290, 34, 82),
            (4, "motorcycle", 3, 20 + frame_idx * 6, 148 + int(np.cos(frame_idx / 16) * 12), 86, 34),
        ]
    elif scene == "dwell_and_edge_cases":
        person_x = min(width // 2 + 60, 60 + frame_idx * 3)
        objects = [
            (1, "person", 0, person_x, 280, 34, 84),
            (2, "car", 2, width - 34 - frame_idx // 4, 374, 112, 48),
            (3, "truck", 7, 120, 194, 130, 56),
        ]
    elif scene == "occlusion_and_counting":
        objects = [
            (1, "car", 2, -70 + frame_idx * 5, 334, 100, 46),
            (2, "car", 2, width - 120 - frame_idx * 3, 330, 100, 46),
            (3, "person", 0, 410, 260 + int(np.sin(frame_idx / 10) * 20), 34, 82),
            (4, "truck", 7, 190 + frame_idx * 2, 204, 128, 56),
        ]
    else:
        raise ValueError(f"Unknown synthetic scene: {scene}")

    for track_id, class_name, class_id, x, y, w, h in objects:
        x, y, w, h, truncated = _clip_box(int(x), int(y), int(w), int(h), width, height)
        if w <= 2 or h <= 2:
            continue
        occluded = scene == "occlusion_and_counting" and track_id in {1, 2} and 60 <= frame_idx <= 95
        boxes.append(SyntheticBox(frame_idx, track_id, class_id, class_name, x, y, w, h, occluded=occluded, truncated=truncated))
    return boxes


def generate_synthetic_scene(
    scene: str,
    path: Path | None = None,
    gt_path: Path | None = None,
    frames: int = 160,
    width: int = 960,
    height: int = 540,
    fps: float = 20.0,
) -> dict:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    path = path or SYNTHETIC_DIR / f"{scene}.mp4"
    gt_path = gt_path or SYNTHETIC_DIR / f"{scene}_gt.csv"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter")

    rows = []
    line_x = width // 2
    preview_path = SYNTHETIC_DIR / f"{scene}_preview.jpg"
    for frame_idx in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        _draw_scene_background(frame, scene, line_x)
        boxes = _boxes_for_frame(scene, frame_idx, width, height)
        if scene == "occlusion_and_counting" and 66 <= frame_idx <= 88:
            cv2.rectangle(frame, (390, 310), (555, 392), (38, 44, 48), -1)
        for box in boxes:
            _draw_object(frame, box)
            rows.append(box.as_row(scene))
        if frame_idx == min(30, frames - 1):
            cv2.imwrite(str(preview_path), frame)
        writer.write(frame)
    writer.release()

    with gt_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["scene", "frame", "track_id", "class_id", "class_name", "x", "y", "w", "h", "occluded", "truncated"]
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    return {
        "scene": scene,
        "video": _repo_path(path),
        "ground_truth": _repo_path(gt_path),
        "preview": _repo_path(preview_path),
        "frames": frames,
        "fps": fps,
        "width": width,
        "height": height,
        "objects": len(rows),
    }


def generate_synthetic_benchmark(frames: int = 160) -> dict:
    scenes = ["traffic_crossing", "dwell_and_edge_cases", "occlusion_and_counting"]
    manifest = {"dataset": "synthetic_video_analytics_benchmark", "scenes": []}
    for scene in scenes:
        manifest["scenes"].append(generate_synthetic_scene(scene, frames=frames))
    manifest_path = SYNTHETIC_DIR / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    manifest["manifest"] = _repo_path(manifest_path)
    return manifest


def generate_video(path: Path | None = None, frames: int = 120, width: int = 640, height: int = 360) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = path or DATA_DIR / "sample_traffic.mp4"
    gt_path = path.with_name(f"{path.stem}_gt.csv")
    generate_synthetic_scene("traffic_crossing", path=path, gt_path=gt_path, frames=frames, width=width, height=height)
    return path

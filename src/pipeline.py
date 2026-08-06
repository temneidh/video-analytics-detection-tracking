from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .annotations import export_coco, export_mot
from .config import OUT_DIR
from .detectors import Detection, OpenCVDetector, YOLODetector, create_detector
from .evaluation import evaluate_video_against_ground_truth, write_evaluation_json, write_evaluation_report
from .events import EventAnalyzer
from .tracker import CentroidTracker


@dataclass(frozen=True)
class PipelineConfig:
    detector: str = "hybrid"
    tracker: str = "centroid"
    min_area: int = 280
    line_position: float = 0.5
    max_frames: int | None = None
    yolo_model: str = "yolo11n.pt"
    yolo_conf: float = 0.25


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def _make_run_dir(output_dir: Path, run_name: str | None) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    if run_name:
        run_dir = output_dir / "runs" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    return output_dir


def _write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _paths(run_dir: Path, media_type: str) -> dict[str, Path]:
    paths = {
        "detections_csv": run_dir / "detections.csv",
        "events_csv": run_dir / "events.csv",
        "track_summary_csv": run_dir / "track_summary.csv",
        "metrics_json": run_dir / "metrics.json",
        "summary_json": run_dir / "summary.json",
        "annotations_coco": run_dir / "annotations_coco.json",
        "tracks_mot": run_dir / "tracks_mot.txt",
    }
    if media_type == "video":
        paths.update(
            {
                "annotated_video": run_dir / "annotated_video.mp4",
                "preview": run_dir / "preview.jpg",
                "heatmap": run_dir / "heatmap.jpg",
                "evaluation_json": run_dir / "evaluation.json",
                "evaluation_report": run_dir / "evaluation_report.md",
            }
        )
    else:
        paths["annotated_image"] = run_dir / "annotated_image.jpg"
    return paths


def _detector_runtime(cfg: PipelineConfig) -> tuple[object, list[str], str]:
    warnings = []
    if cfg.detector == "yolo":
        try:
            return create_detector("yolo", yolo_model=cfg.yolo_model, yolo_conf=cfg.yolo_conf), warnings, "yolo"
        except RuntimeError as exc:
            warnings.append(str(exc))
            warnings.append("Falling back to OpenCV hybrid detector so the local demo remains runnable.")
            return OpenCVDetector(mode="hybrid", min_area=cfg.min_area), warnings, "opencv_fallback"
    return OpenCVDetector(mode=cfg.detector, min_area=cfg.min_area), warnings, "opencv"


def _tracks_from_bytetrack(detections: list[Detection], previous: dict[int, tuple[int, int]]) -> list[dict]:
    tracks = []
    for idx, det in enumerate(detections, start=1):
        track_id = det.track_id if det.track_id is not None else idx
        centroid = det.centroid
        tracks.append(
            {
                "id": int(track_id),
                "box": det.box,
                "centroid": centroid,
                "previous_centroid": previous.get(int(track_id), centroid),
                "confidence": det.confidence,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "source": det.source,
                "path": [centroid],
            }
        )
        previous[int(track_id)] = centroid
    return tracks


def _track_rows(frame_idx: int, fps: float, tracks: list[dict]) -> list[dict]:
    rows = []
    timestamp_sec = frame_idx / fps if fps else 0.0
    for tr in tracks:
        x, y, w, h = [int(v) for v in tr["box"]]
        cx, cy = [int(v) for v in tr["centroid"]]
        rows.append(
            {
                "frame": frame_idx,
                "timestamp_sec": round(timestamp_sec, 3),
                "track_id": int(tr["id"]),
                "class_id": int(tr.get("class_id", -1)),
                "class_name": tr.get("class_name", "object"),
                "confidence": round(float(tr.get("confidence", 1.0)), 4),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cx": cx,
                "cy": cy,
                "area": w * h,
                "source": tr.get("source", "unknown"),
            }
        )
    return rows


def _draw_tracks(frame, tracks: list[dict], line_x: int | None = None) -> None:
    if line_x is not None:
        cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (244, 244, 244), 2)
        cv2.putText(frame, "counting line", (line_x + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (244, 244, 244), 2)
    for tr in tracks:
        tid = int(tr["id"])
        x, y, w, h = [int(v) for v in tr["box"]]
        cx, cy = [int(v) for v in tr["centroid"]]
        class_name = tr.get("class_name", "object")
        color = (52, 211, 153) if tid % 2 else (250, 204, 21)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
        label = f"{class_name} #{tid}"
        cv2.putText(frame, label, (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 3)
        cv2.putText(frame, label, (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        path = tr.get("path", [])
        for p1, p2 in zip(path[-18:-1], path[-17:]):
            cv2.line(frame, p1, p2, (99, 102, 241), 2)


def _write_video_artifacts(paths: dict[str, Path], height: int, width: int, heatmap: np.ndarray, preview_frame) -> None:
    if heatmap.max() > 0:
        heatmap_img = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap_img = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_TURBO)
    else:
        heatmap_img = np.full((height, width, 3), 22, dtype=np.uint8)
    cv2.imwrite(str(paths["heatmap"]), heatmap_img)
    if preview_frame is not None:
        cv2.imwrite(str(paths["preview"]), preview_frame)
    else:
        cv2.imwrite(str(paths["preview"]), heatmap_img)


def process_video(
    video_path: Path,
    output_dir: Path = OUT_DIR,
    run_name: str | None = None,
    detector: str = "hybrid",
    tracker: str = "centroid",
    min_area: int = 280,
    line_position: float = 0.5,
    max_frames: int | None = None,
    yolo_model: str = "yolo11n.pt",
    yolo_conf: float = 0.25,
    ground_truth_csv: Path | None = None,
) -> dict:
    cfg = PipelineConfig(
        detector=detector,
        tracker=tracker,
        min_area=min_area,
        line_position=_clamp(line_position, 0.1, 0.9),
        max_frames=max_frames,
        yolo_model=yolo_model,
        yolo_conf=yolo_conf,
    )
    run_dir = _make_run_dir(output_dir, run_name)
    paths = _paths(run_dir, "video")
    runtime_detector, warnings, detector_runtime = _detector_runtime(cfg)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    line_x = int(width * cfg.line_position)
    writer = cv2.VideoWriter(str(paths["annotated_video"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not open output VideoWriter")

    centroid_tracker = CentroidTracker(max_distance=max(45.0, width * 0.12), max_missing=10)
    event_analyzer = EventAnalyzer(fps=fps, line_x=line_x, frame_width=width, frame_height=height)
    previous_bytetrack_centroids: dict[int, tuple[int, int]] = {}
    heatmap = np.zeros((height, width), dtype=np.float32)
    detection_rows: list[dict] = []
    active_counts: list[int] = []
    unique_ids: set[int] = set()
    preview_frame = None
    frame_count = 0
    started = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if cfg.max_frames is not None and frame_count >= cfg.max_frames:
            break

        use_bytetrack = cfg.detector == "yolo" and cfg.tracker == "bytetrack" and isinstance(runtime_detector, YOLODetector)
        if use_bytetrack:
            detections = runtime_detector.track_bytetrack(frame)
            tracks = _tracks_from_bytetrack(detections, previous_bytetrack_centroids)
            tracker_runtime = "bytetrack"
        else:
            detections = runtime_detector.predict(frame, is_video=True)
            tracks = centroid_tracker.update(detections)
            tracker_runtime = "centroid" if cfg.tracker != "bytetrack" else "centroid_fallback"

        event_analyzer.update(frame_count, tracks)
        active_counts.append(len(tracks))
        for tr in tracks:
            unique_ids.add(int(tr["id"]))
            cx, cy = [int(v) for v in tr["centroid"]]
            if 0 <= cx < width and 0 <= cy < height:
                cv2.circle(heatmap, (cx, cy), max(8, min(width, height) // 40), 1.0, -1)
        detection_rows.extend(_track_rows(frame_count, fps, tracks))
        _draw_tracks(frame, tracks, line_x=line_x)
        cv2.rectangle(frame, (12, 12), (340, 92), (17, 24, 39), -1)
        cv2.putText(frame, f"Frame {frame_count} | {detector_runtime}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        cv2.putText(frame, f"Tracks {len(unique_ids)} | Active {len(tracks)}", (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        writer.write(frame)
        if preview_frame is None and frame_count > 8:
            preview_frame = frame.copy()
        frame_count += 1

    elapsed = max(1e-6, time.perf_counter() - started)
    cap.release()
    writer.release()

    events = event_analyzer.events
    track_summary = event_analyzer.track_summary()
    metrics = {
        "processing_fps": round(frame_count / elapsed, 2),
        "input_fps": round(fps, 2),
        "avg_active_tracks": round(float(np.mean(active_counts)) if active_counts else 0.0, 2),
        "total_detections": len(detection_rows),
        "unique_tracks": len(unique_ids),
        "line_crossings": event_analyzer.event_counts().get("line_crossing", 0),
        "event_counts": event_analyzer.event_counts(),
        "metric_note": "Runtime metrics only. Precision/recall/mAP require ground-truth annotations from MOT/BDD/UA-DETRAC.",
    }

    detection_fields = ["frame", "timestamp_sec", "track_id", "class_id", "class_name", "confidence", "x", "y", "w", "h", "cx", "cy", "area", "source"]
    event_fields = ["frame", "timestamp_sec", "track_id", "class_name", "event", "direction", "x", "y"]
    track_fields = ["track_id", "class_name", "first_frame", "last_frame", "visible_frames", "dwell_time_sec", "crossed_line", "long_dwell"]
    _write_csv(paths["detections_csv"], detection_rows, detection_fields)
    _write_csv(paths["events_csv"], events, event_fields)
    _write_csv(paths["track_summary_csv"], track_summary, track_fields)
    export_coco(paths["annotations_coco"], frame_count, width, height, detection_rows)
    export_mot(paths["tracks_mot"], detection_rows)
    _write_video_artifacts(paths, height, width, heatmap, preview_frame)
    _write_json(paths["metrics_json"], metrics)
    evaluation = None
    if ground_truth_csv and Path(ground_truth_csv).exists():
        evaluation = evaluate_video_against_ground_truth(paths["detections_csv"], Path(ground_truth_csv))
        write_evaluation_json(evaluation, paths["evaluation_json"])
        write_evaluation_report(evaluation, paths["evaluation_report"])

    summary = {
        "run_id": run_dir.name if run_name else "latest",
        "media_type": "video",
        "input_file": str(video_path),
        "frames": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(frame_count / fps, 2) if fps else 0,
        "detector": cfg.detector,
        "tracker": cfg.tracker,
        "detector_runtime": detector_runtime,
        "tracker_runtime": tracker_runtime if frame_count else cfg.tracker,
        "yolo_model": cfg.yolo_model if cfg.detector == "yolo" else None,
        "min_area": cfg.min_area,
        "line_position": cfg.line_position,
        "unique_tracks": len(unique_ids),
        "total_detections": len(detection_rows),
        "events": len(events),
        "direction_counts": event_analyzer.direction_counts(),
        "event_counts": event_analyzer.event_counts(),
        "processing_fps": metrics["processing_fps"],
        "avg_active_tracks": metrics["avg_active_tracks"],
        "evaluation": evaluation,
        "warnings": warnings,
        "files": {key: str(value) for key, value in paths.items()},
    }
    _write_json(paths["summary_json"], summary)
    return summary


def process_image(
    image_path: Path,
    output_dir: Path = OUT_DIR,
    run_name: str | None = None,
    detector: str = "hybrid",
    min_area: int = 280,
    yolo_model: str = "yolo11n.pt",
    yolo_conf: float = 0.25,
) -> dict:
    cfg = PipelineConfig(detector=detector, min_area=min_area, yolo_model=yolo_model, yolo_conf=yolo_conf)
    run_dir = _make_run_dir(output_dir, run_name)
    paths = _paths(run_dir, "image")
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not open image: {image_path}")
    height, width = frame.shape[:2]
    runtime_detector, warnings, detector_runtime = _detector_runtime(cfg)
    detections = runtime_detector.predict(frame, is_video=False)
    tracks = []
    for idx, det in enumerate(detections, start=1):
        tracks.append(
            {
                "id": idx,
                "box": det.box,
                "centroid": det.centroid,
                "confidence": det.confidence,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "source": det.source,
                "path": [det.centroid],
            }
        )

    detection_rows = _track_rows(0, 1.0, tracks)
    annotated = frame.copy()
    _draw_tracks(annotated, tracks)
    cv2.imwrite(str(paths["annotated_image"]), annotated)
    _write_csv(paths["detections_csv"], detection_rows, ["frame", "timestamp_sec", "track_id", "class_id", "class_name", "confidence", "x", "y", "w", "h", "cx", "cy", "area", "source"])
    export_coco(paths["annotations_coco"], 1, width, height, detection_rows)
    export_mot(paths["tracks_mot"], detection_rows)
    metrics = {
        "total_detections": len(detection_rows),
        "unique_tracks": len(tracks),
        "metric_note": "Image run. Tracking and dwell metrics require video input.",
    }
    _write_json(paths["metrics_json"], metrics)
    _write_csv(paths["events_csv"], [], ["frame", "timestamp_sec", "track_id", "class_name", "event", "direction", "x", "y"])
    _write_csv(paths["track_summary_csv"], [], ["track_id", "class_name", "first_frame", "last_frame", "visible_frames", "dwell_time_sec", "crossed_line", "long_dwell"])

    summary = {
        "run_id": run_dir.name if run_name else "latest",
        "media_type": "image",
        "input_file": str(image_path),
        "frames": 1,
        "width": width,
        "height": height,
        "detector": cfg.detector,
        "tracker": "none",
        "detector_runtime": detector_runtime,
        "tracker_runtime": "none",
        "yolo_model": cfg.yolo_model if cfg.detector == "yolo" else None,
        "min_area": cfg.min_area,
        "unique_tracks": len(tracks),
        "total_detections": len(detection_rows),
        "events": 0,
        "event_counts": {},
        "warnings": warnings,
        "files": {key: str(value) for key, value in paths.items()},
    }
    _write_json(paths["summary_json"], summary)
    return summary


def detect_colored_objects(frame: np.ndarray, min_area: int = 280) -> list[tuple[int, int, int, int]]:
    return [det.box for det in OpenCVDetector(mode="bright", min_area=min_area).predict(frame, is_video=False)]


def detect_image_objects(frame: np.ndarray, detector: str = "hybrid", min_area: int = 280) -> list[tuple[int, int, int, int]]:
    return [det.box for det in OpenCVDetector(mode=detector, min_area=min_area).predict(frame, is_video=False)]

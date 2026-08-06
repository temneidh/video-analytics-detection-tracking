from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from .config import COCO_TRACK_CLASSES


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float = 1.0
    class_id: int = -1
    class_name: str = "object"
    source: str = "opencv"
    track_id: int | None = None

    @property
    def centroid(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return 0.0 if union <= 0 else inter / union


def dedupe_detections(detections: Iterable[Detection], threshold: float = 0.35) -> list[Detection]:
    ordered = sorted(detections, key=lambda det: det.area * det.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if all(iou(det.box, existing.box) < threshold for existing in kept):
            kept.append(det)
    return kept


def boxes_from_mask(mask: np.ndarray, min_area: int, source: str = "opencv") -> list[Detection]:
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = mask.shape[0] * mask.shape[1]
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > frame_area * 0.65:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 10 or h < 10:
            continue
        detections.append(Detection(box=(x, y, w, h), class_name="object", source=source))
    return dedupe_detections(detections)


class OpenCVDetector:
    def __init__(self, mode: str = "hybrid", min_area: int = 280) -> None:
        self.mode = mode
        self.min_area = min_area
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=28, detectShadows=True)

    def _color(self, frame: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        mask = cv2.inRange(saturation, 45, 255)
        mask = cv2.bitwise_and(mask, cv2.inRange(value, 55, 255))
        return boxes_from_mask(mask, self.min_area, source="opencv_color")

    def _motion(self, frame: np.ndarray) -> list[Detection]:
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = self.subtractor.apply(blurred)
        _, mask = cv2.threshold(mask, 210, 255, cv2.THRESH_BINARY)
        return boxes_from_mask(mask, self.min_area, source="opencv_motion")

    def _edge(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
        return boxes_from_mask(edges, self.min_area, source="opencv_edge")

    def predict(self, frame: np.ndarray, is_video: bool = True) -> list[Detection]:
        if self.mode == "motion" and is_video:
            return self._motion(frame)
        if self.mode == "bright":
            return self._color(frame)
        if self.mode == "edge" or (self.mode == "motion" and not is_video):
            return self._edge(frame)
        detections = [*self._color(frame)]
        if is_video:
            detections.extend(self._motion(frame))
        else:
            detections.extend(self._edge(frame))
        return dedupe_detections(detections)


class YOLODetector:
    def __init__(self, model_name: str = "yolo11n.pt", conf: float = 0.25, classes: list[int] | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed. Install requirements-yolo.txt to enable YOLO.") from exc
        self.model = YOLO(model_name)
        self.model_name = model_name
        self.conf = conf
        self.classes = classes or sorted(COCO_TRACK_CLASSES)

    def predict(self, frame: np.ndarray, is_video: bool = True) -> list[Detection]:
        results = self.model.predict(frame, conf=self.conf, classes=self.classes, verbose=False)
        if not results:
            return []
        names = getattr(results[0], "names", {})
        detections: list[Detection] = []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return detections
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            class_id = int(box.cls[0].detach().cpu().item()) if box.cls is not None else -1
            confidence = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 1.0
            detections.append(
                Detection(
                    box=(x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                    confidence=confidence,
                    class_id=class_id,
                    class_name=str(names.get(class_id, COCO_TRACK_CLASSES.get(class_id, "object"))),
                    source=f"yolo:{self.model_name}",
                )
            )
        return detections

    def track_bytetrack(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.track(
            frame,
            conf=self.conf,
            classes=self.classes,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        if not results:
            return []
        names = getattr(results[0], "names", {})
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return []
        detections: list[Detection] = []
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            class_id = int(box.cls[0].detach().cpu().item()) if box.cls is not None else -1
            confidence = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 1.0
            track_id = int(box.id[0].detach().cpu().item()) if box.id is not None else None
            detections.append(
                Detection(
                    box=(x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                    confidence=confidence,
                    class_id=class_id,
                    class_name=str(names.get(class_id, COCO_TRACK_CLASSES.get(class_id, "object"))),
                    source=f"yolo_bytetrack:{self.model_name}",
                    track_id=track_id,
                )
            )
        return detections


def create_detector(kind: str, min_area: int = 280, yolo_model: str = "yolo11n.pt", yolo_conf: float = 0.25):
    if kind == "yolo":
        return YOLODetector(model_name=yolo_model, conf=yolo_conf)
    return OpenCVDetector(mode=kind, min_area=min_area)

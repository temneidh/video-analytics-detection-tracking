from __future__ import annotations

import math
from typing import Any

from .detectors import Detection


class CentroidTracker:
    def __init__(self, max_distance: float = 70.0, max_missing: int = 8) -> None:
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    @staticmethod
    def _centroid(box: tuple[int, int, int, int]) -> tuple[int, int]:
        x, y, w, h = box
        return (x + w // 2, y + h // 2)

    def update(self, boxes: list[tuple[int, int, int, int]] | list[Detection]) -> list[dict[str, Any]]:
        detections = []
        for item in boxes:
            if isinstance(item, Detection):
                detections.append(
                    {
                        "box": item.box,
                        "centroid": item.centroid,
                        "confidence": item.confidence,
                        "class_id": item.class_id,
                        "class_name": item.class_name,
                        "source": item.source,
                    }
                )
            else:
                detections.append({"box": item, "centroid": self._centroid(item), "confidence": 1.0, "class_id": -1, "class_name": "object", "source": "unknown"})
        assigned_tracks: set[int] = set()
        assigned_dets: set[int] = set()

        pairs = []
        for tid, track in self.tracks.items():
            for did, det in enumerate(detections):
                dist = math.dist(track["centroid"], det["centroid"])
                pairs.append((dist, tid, did))
        for dist, tid, did in sorted(pairs):
            if dist > self.max_distance or tid in assigned_tracks or did in assigned_dets:
                continue
            self.tracks[tid]["previous_centroid"] = self.tracks[tid]["centroid"]
            self.tracks[tid].update(detections[did])
            self.tracks[tid]["missing"] = 0
            self.tracks[tid]["path"].append(detections[did]["centroid"])
            assigned_tracks.add(tid)
            assigned_dets.add(did)

        updated_this_frame = set(assigned_tracks)
        for did, det in enumerate(detections):
            if did in assigned_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                **det,
                "previous_centroid": det["centroid"],
                "missing": 0,
                "path": [det["centroid"]],
                "crossed": False,
            }
            updated_this_frame.add(tid)

        for tid in list(self.tracks):
            if tid not in updated_this_frame:
                self.tracks[tid]["missing"] += 1
            if self.tracks[tid]["missing"] > self.max_missing:
                del self.tracks[tid]

        return [{"id": tid, **track} for tid, track in self.tracks.items() if track["missing"] == 0]

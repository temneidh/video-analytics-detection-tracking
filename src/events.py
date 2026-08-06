from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrackMemory:
    first_frame: int
    last_frame: int
    first_seen_sec: float
    last_seen_sec: float
    class_name: str = "object"
    total_visible_frames: int = 0
    crossed: bool = False
    stationary_frames: int = 0
    last_centroid: tuple[int, int] | None = None


@dataclass
class EventAnalyzer:
    fps: float
    line_x: int
    frame_width: int
    frame_height: int
    dwell_threshold_sec: float = 2.0
    stationary_threshold_sec: float = 1.2
    edge_margin_ratio: float = 0.04
    memory: dict[int, TrackMemory] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)

    def update(self, frame_idx: int, tracks: list[dict]) -> None:
        timestamp_sec = frame_idx / self.fps if self.fps else 0.0
        active_track_ids = set()
        for track in tracks:
            track_id = int(track["id"])
            active_track_ids.add(track_id)
            cx, cy = [int(v) for v in track["centroid"]]
            x, y, w, h = [int(v) for v in track["box"]]
            class_name = track.get("class_name", "object")
            memory = self.memory.get(track_id)
            if memory is None:
                memory = TrackMemory(
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    first_seen_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    class_name=class_name,
                    total_visible_frames=0,
                    last_centroid=(cx, cy),
                )
                self.memory[track_id] = memory

            previous = track.get("previous_centroid", memory.last_centroid or (cx, cy))
            previous_x = int(previous[0])
            if not memory.crossed and ((previous_x < self.line_x <= cx) or (previous_x > self.line_x >= cx)):
                memory.crossed = True
                self.events.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 3),
                        "track_id": track_id,
                        "class_name": class_name,
                        "event": "line_crossing",
                        "direction": "left_to_right" if previous_x < cx else "right_to_left",
                        "x": cx,
                        "y": cy,
                    }
                )

            if memory.last_centroid:
                dx = abs(cx - memory.last_centroid[0])
                dy = abs(cy - memory.last_centroid[1])
                memory.stationary_frames = memory.stationary_frames + 1 if dx + dy <= 3 else 0
            stationary_sec = memory.stationary_frames / self.fps if self.fps else 0
            if stationary_sec >= self.stationary_threshold_sec and stationary_sec % self.stationary_threshold_sec < (1 / max(self.fps, 1)):
                self.events.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 3),
                        "track_id": track_id,
                        "class_name": class_name,
                        "event": "stationary_object",
                        "direction": "none",
                        "x": cx,
                        "y": cy,
                    }
                )

            edge_margin = int(self.frame_width * self.edge_margin_ratio)
            if x <= edge_margin or x + w >= self.frame_width - edge_margin:
                self.events.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 3),
                        "track_id": track_id,
                        "class_name": class_name,
                        "event": "edge_case_partial_object",
                        "direction": "none",
                        "x": cx,
                        "y": cy,
                    }
                )

            memory.last_frame = frame_idx
            memory.last_seen_sec = timestamp_sec
            memory.total_visible_frames += 1
            memory.class_name = class_name
            memory.last_centroid = (cx, cy)

    def track_summary(self) -> list[dict]:
        rows = []
        for track_id, memory in sorted(self.memory.items()):
            dwell_sec = memory.total_visible_frames / self.fps if self.fps else 0.0
            rows.append(
                {
                    "track_id": track_id,
                    "class_name": memory.class_name,
                    "first_frame": memory.first_frame,
                    "last_frame": memory.last_frame,
                    "visible_frames": memory.total_visible_frames,
                    "dwell_time_sec": round(dwell_sec, 3),
                    "crossed_line": memory.crossed,
                    "long_dwell": dwell_sec >= self.dwell_threshold_sec,
                }
            )
        return rows

    def direction_counts(self) -> dict:
        crossings = [event for event in self.events if event["event"] == "line_crossing"]
        return {
            "left_to_right": sum(1 for event in crossings if event["direction"] == "left_to_right"),
            "right_to_left": sum(1 for event in crossings if event["direction"] == "right_to_left"),
        }

    def event_counts(self) -> dict:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event["event"]] = counts.get(event["event"], 0) + 1
        return counts


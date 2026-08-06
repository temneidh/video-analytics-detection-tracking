from __future__ import annotations

import json
from pathlib import Path


def export_coco(path: Path, frame_count: int, width: int, height: int, detections: list[dict]) -> None:
    categories_by_name: dict[str, int] = {}
    annotations = []
    for idx, row in enumerate(detections, start=1):
        class_name = row.get("class_name", "object")
        if class_name not in categories_by_name:
            categories_by_name[class_name] = len(categories_by_name) + 1
        category_id = categories_by_name[class_name]
        annotations.append(
            {
                "id": idx,
                "image_id": int(row["frame"]),
                "category_id": category_id,
                "bbox": [int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])],
                "area": int(row["area"]),
                "iscrowd": 0,
                "score": float(row.get("confidence", 1.0)),
                "track_id": int(row.get("track_id", -1)),
            }
        )
    payload = {
        "images": [
            {
                "id": frame_id,
                "file_name": f"frame_{frame_id:06d}.jpg",
                "width": width,
                "height": height,
            }
            for frame_id in range(frame_count)
        ],
        "categories": [{"id": cid, "name": name} for name, cid in sorted(categories_by_name.items(), key=lambda item: item[1])],
        "annotations": annotations,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def export_mot(path: Path, detections: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in detections:
            frame = int(row["frame"]) + 1
            track_id = int(row.get("track_id", -1))
            confidence = float(row.get("confidence", 1.0))
            f.write(
                f"{frame},{track_id},{int(row['x'])},{int(row['y'])},{int(row['w'])},{int(row['h'])},{confidence:.4f},-1,-1,-1\n"
            )


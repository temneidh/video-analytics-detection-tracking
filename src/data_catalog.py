from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

from .config import DATA_DIR, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


@dataclass(frozen=True)
class DatasetCard:
    name: str
    task: str
    scale: str
    classes: str
    annotation_format: str
    source_url: str
    local_subdir: str
    notes: str


DATASET_CATALOG = [
    DatasetCard(
        name="Synthetic Video Analytics Benchmark",
        task="Controlled detection, tracking, counting, dwell, and edge-case evaluation",
        scale="3 generated scenes with frame-level bounding-box ground truth",
        classes="person, car, truck, motorcycle",
        annotation_format="CSV ground truth plus generated COCO/MOT exports",
        source_url="#",
        local_subdir="synthetic_benchmark",
        notes="Small but complete local benchmark so the project can report precision/recall/AP@0.5 without downloading large datasets.",
    ),
    DatasetCard(
        name="MOT17",
        task="Pedestrian multi-object tracking",
        scale="7 train sequences and 7 test sequences with public detections",
        classes="person",
        annotation_format="MOTChallenge txt",
        source_url="https://motchallenge.net/data/MOT17/",
        local_subdir="mot17",
        notes="Good benchmark for tracker evaluation, ID switches, and line-crossing logic.",
    ),
    DatasetCard(
        name="BDD100K",
        task="Driving object detection and multi-object tracking",
        scale="100K driving videos; MOT subset includes annotated frames from many clips",
        classes="person, rider, car, bus, truck, bike, motor, traffic light/sign",
        annotation_format="BDD JSON, convertible to COCO/MOT",
        source_url="https://www.bdd100k.com/",
        local_subdir="bdd100k",
        notes="Best fit for vehicle/person video analytics; large enough for real portfolio evaluation.",
    ),
    DatasetCard(
        name="UA-DETRAC",
        task="Vehicle detection and tracking in fixed traffic cameras",
        scale="100 traffic sequences with over 140K annotated frames",
        classes="vehicle categories",
        annotation_format="UA-DETRAC XML/MAT, convertible to MOT",
        source_url="https://detrac-db.rit.albany.edu/",
        local_subdir="ua_detrac",
        notes="Strong traffic-camera benchmark for counting, congestion, weather, and occlusion cases.",
    ),
    DatasetCard(
        name="Kaggle Driving Video with Object Tracking",
        task="Driving video object tracking subset",
        scale="1,000 driving videos with tracking labels; subset derived from BDD100K",
        classes="BDD-style driving objects",
        annotation_format="Dataset-specific labels",
        source_url="https://www.kaggle.com/datasets/robikscube/driving-video-with-object-tracking",
        local_subdir="kaggle_bdd_tracking",
        notes="Practical Kaggle path when direct BDD100K setup is too heavy for a laptop.",
    ),
]


def catalog_as_dicts() -> list[dict]:
    return [asdict(item) for item in DATASET_CATALOG]


def inventory_local_data(root: Path = DATA_DIR) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    items = []
    total_videos = 0
    total_images = 0
    total_annotation_files = 0
    total_bytes = 0
    for card in DATASET_CATALOG:
        dataset_dir = root / card.local_subdir
        videos = []
        images = []
        annotations = []
        if dataset_dir.exists():
            for path in dataset_dir.rglob("*"):
                if not path.is_file():
                    continue
                total_bytes += path.stat().st_size
                suffix = path.suffix.lower()
                if suffix in VIDEO_EXTENSIONS:
                    videos.append(path)
                elif suffix in IMAGE_EXTENSIONS:
                    images.append(path)
                elif suffix in {".txt", ".json", ".xml", ".csv", ".mat"}:
                    annotations.append(path)
        total_videos += len(videos)
        total_images += len(images)
        total_annotation_files += len(annotations)
        items.append(
            {
                "name": card.name,
                "local_subdir": str(dataset_dir),
                "present": dataset_dir.exists(),
                "videos": len(videos),
                "images": len(images),
                "annotation_files": len(annotations),
            }
        )
    sample_videos = list(root.glob("*.mp4"))
    sample_images = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return {
        "root": str(root),
        "datasets": items,
        "totals": {
            "videos": total_videos,
            "images": total_images,
            "annotation_files": total_annotation_files,
            "bytes": total_bytes,
            "sample_videos": len(sample_videos),
            "sample_images": len(sample_images),
        },
    }

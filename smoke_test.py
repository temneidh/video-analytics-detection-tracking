from pathlib import Path

import cv2
import numpy as np

from src.pipeline import process_image, process_video
from src.evaluation import evaluate_video_against_ground_truth
from src.sample_video import DATA_DIR, generate_video


def make_sample_image() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "sample_frame.jpg"
    image = np.full((360, 640, 3), 238, dtype=np.uint8)
    cv2.rectangle(image, (80, 130), (190, 230), (40, 180, 255), -1)
    cv2.circle(image, (380, 180), 54, (70, 150, 230), -1)
    cv2.rectangle(image, (455, 95), (560, 265), (85, 210, 130), -1)
    cv2.imwrite(str(path), image)
    return path


def main() -> None:
    video = generate_video(frames=100)
    gt_path = video.with_name(f"{video.stem}_gt.csv")
    video_result = process_video(video, run_name="smoke_video", detector="hybrid", min_area=220, ground_truth_csv=gt_path)
    assert Path(video_result["files"]["annotated_video"]).exists()
    assert Path(video_result["files"]["events_csv"]).exists()
    assert Path(video_result["files"]["detections_csv"]).exists()
    assert Path(video_result["files"]["track_summary_csv"]).exists()
    assert Path(video_result["files"]["metrics_json"]).exists()
    assert Path(video_result["files"]["annotations_coco"]).exists()
    assert Path(video_result["files"]["tracks_mot"]).exists()
    assert video_result["frames"] == 100
    assert video_result["unique_tracks"] >= 2
    assert video_result["event_counts"]["line_crossing"] >= 1
    eval_metrics = evaluate_video_against_ground_truth(Path(video_result["files"]["detections_csv"]), gt_path)
    assert video_result["evaluation"]["ground_truth_objects"] == eval_metrics["ground_truth_objects"]
    assert eval_metrics["ground_truth_objects"] > 0
    assert eval_metrics["predictions"] > 0
    assert eval_metrics["precision"] >= 0.25

    image_result = process_image(make_sample_image(), run_name="smoke_image", detector="hybrid", min_area=180)
    assert Path(image_result["files"]["annotated_image"]).exists()
    assert Path(image_result["files"]["detections_csv"]).exists()
    assert Path(image_result["files"]["annotations_coco"]).exists()
    assert image_result["total_detections"] >= 2

    print("OK project_2 smoke test")
    print({"video": video_result, "image": image_result, "eval": eval_metrics})


if __name__ == "__main__":
    main()

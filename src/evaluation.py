from __future__ import annotations

import csv
import json
from pathlib import Path

from .detectors import iou


def evaluate_frame_detections(
    predictions: list[tuple[int, int, int, int]],
    ground_truth: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.5,
) -> dict:
    matched_gt: set[int] = set()
    true_positive = 0
    for pred in predictions:
        best_idx = -1
        best_iou = 0.0
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            score = iou(pred, gt)
            if score > best_iou:
                best_iou = score
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            true_positive += 1
    false_positive = len(predictions) - true_positive
    false_negative = len(ground_truth) - true_positive
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "iou_threshold": iou_threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _read_box_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _box(row: dict) -> tuple[int, int, int, int]:
    return (int(float(row["x"])), int(float(row["y"])), int(float(row["w"])), int(float(row["h"])))


def _frame(row: dict) -> int:
    return int(float(row["frame"]))


def average_precision_at_iou(predictions: list[dict], ground_truth: list[dict], iou_threshold: float = 0.5) -> dict:
    gt_by_frame: dict[int, list[tuple[int, dict]]] = {}
    for idx, row in enumerate(ground_truth):
        gt_by_frame.setdefault(_frame(row), []).append((idx, row))

    matched: set[int] = set()
    tp_flags = []
    fp_flags = []
    ordered = sorted(predictions, key=lambda row: float(row.get("confidence") or 1.0), reverse=True)
    for pred in ordered:
        frame_gt = gt_by_frame.get(_frame(pred), [])
        best_idx = -1
        best_iou = 0.0
        for gt_idx, gt in frame_gt:
            if gt_idx in matched:
                continue
            score = iou(_box(pred), _box(gt))
            if score > best_iou:
                best_iou = score
                best_idx = gt_idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched.add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    if not ground_truth:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0}

    precisions = []
    recalls = []
    tp_total = 0
    fp_total = 0
    for tp, fp in zip(tp_flags, fp_flags):
        tp_total += tp
        fp_total += fp
        precisions.append(tp_total / max(1, tp_total + fp_total))
        recalls.append(tp_total / len(ground_truth))

    ap = 0.0
    for threshold in [x / 10 for x in range(11)]:
        candidates = [precision for precision, recall in zip(precisions, recalls) if recall >= threshold]
        ap += max(candidates) if candidates else 0.0
    ap /= 11
    return {
        "ap": round(ap, 4),
        "precision": round(precisions[-1] if precisions else 0.0, 4),
        "recall": round(recalls[-1] if recalls else 0.0, 4),
    }


def evaluate_video_against_ground_truth(
    detections_csv: Path,
    ground_truth_csv: Path,
    iou_threshold: float = 0.5,
    class_agnostic: bool = True,
) -> dict:
    predictions = _read_box_csv(detections_csv)
    ground_truth = _read_box_csv(ground_truth_csv)
    if not class_agnostic:
        predictions = [row for row in predictions if row.get("class_name")]
        ground_truth = [row for row in ground_truth if row.get("class_name")]

    frames = sorted({_frame(row) for row in [*predictions, *ground_truth]})
    aggregate = {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    absolute_count_errors = []
    for frame in frames:
        pred_frame = [_box(row) for row in predictions if _frame(row) == frame]
        gt_frame = [_box(row) for row in ground_truth if _frame(row) == frame]
        frame_metrics = evaluate_frame_detections(pred_frame, gt_frame, iou_threshold=iou_threshold)
        aggregate["true_positive"] += frame_metrics["true_positive"]
        aggregate["false_positive"] += frame_metrics["false_positive"]
        aggregate["false_negative"] += frame_metrics["false_negative"]
        absolute_count_errors.append(abs(len(pred_frame) - len(gt_frame)))

    tp = aggregate["true_positive"]
    fp = aggregate["false_positive"]
    fn = aggregate["false_negative"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    ap = average_precision_at_iou(predictions, ground_truth, iou_threshold=iou_threshold)
    class_counts: dict[str, int] = {}
    for row in ground_truth:
        name = row.get("class_name", "object")
        class_counts[name] = class_counts.get(name, 0) + 1
    return {
        "iou_threshold": iou_threshold,
        "class_agnostic": class_agnostic,
        "frames": len(frames),
        "predictions": len(predictions),
        "ground_truth_objects": len(ground_truth),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap50": ap["ap"],
        "mean_absolute_count_error": round(sum(absolute_count_errors) / max(1, len(absolute_count_errors)), 4),
        "ground_truth_class_counts": class_counts,
        "metric_note": "Class-agnostic AP@0.5/precision/recall over generated ground-truth boxes. Use MOT/BDD/UA-DETRAC labels for real benchmark scores.",
    }


def write_evaluation_report(metrics: dict, path: Path) -> None:
    lines = [
        "# Detection Evaluation Report",
        "",
        f"- Frames: **{metrics['frames']}**",
        f"- Predictions: **{metrics['predictions']}**",
        f"- Ground-truth objects: **{metrics['ground_truth_objects']}**",
        f"- Precision@IoU{metrics['iou_threshold']}: **{metrics['precision']}**",
        f"- Recall@IoU{metrics['iou_threshold']}: **{metrics['recall']}**",
        f"- F1: **{metrics['f1']}**",
        f"- AP@0.5: **{metrics['ap50']}**",
        f"- Mean absolute count error/frame: **{metrics['mean_absolute_count_error']}**",
        "",
        "## Ground-Truth Class Counts",
        "",
    ]
    for name, count in sorted(metrics["ground_truth_class_counts"].items()):
        lines.append(f"- `{name}`: {count}")
    lines.extend(["", metrics["metric_note"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_evaluation_json(metrics: dict, path: Path) -> None:
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

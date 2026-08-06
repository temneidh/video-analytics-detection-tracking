from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from src.config import IMAGE_EXTENSIONS, OUT_DIR, RUNS_DIR, UPLOAD_DIR, VIDEO_EXTENSIONS
from src.data_catalog import catalog_as_dicts, inventory_local_data
from src.pipeline import process_image, process_video
from src.sample_video import generate_synthetic_scene


ROOT = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 160 * 1024 * 1024


def _run_id(prefix: str) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def _read_summary(run_id: str) -> dict:
    summary_path = RUNS_DIR / secure_filename(run_id) / "summary.json"
    if not summary_path.exists():
        abort(404)
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _recent_runs(limit: int = 6) -> list[dict]:
    if not RUNS_DIR.exists():
        return []
    summaries = sorted(RUNS_DIR.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs = []
    for path in summaries[:limit]:
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            runs.append(data)
        except json.JSONDecodeError:
            continue
    return runs


def _relative_output(path_value: str | None) -> str | None:
    if not path_value:
        return None
    path = Path(path_value).resolve()
    try:
        return str(path.relative_to(OUT_DIR.resolve())).replace("\\", "/")
    except ValueError:
        return None


def _parse_config() -> dict:
    detector = request.form.get("detector", "hybrid")
    if detector not in {"hybrid", "motion", "bright", "edge", "yolo"}:
        detector = "hybrid"
    tracker = request.form.get("tracker", "centroid")
    if tracker not in {"centroid", "bytetrack"}:
        tracker = "centroid"
    try:
        min_area = int(request.form.get("min_area", "280"))
    except ValueError:
        min_area = 280
    try:
        line_position = float(request.form.get("line_position", "0.5"))
    except ValueError:
        line_position = 0.5
    max_frames_raw = request.form.get("max_frames", "").strip()
    max_frames = None
    if max_frames_raw:
        try:
            max_frames = max(1, int(max_frames_raw))
        except ValueError:
            max_frames = None
    yolo_model = request.form.get("yolo_model", "yolo11n.pt").strip() or "yolo11n.pt"
    try:
        yolo_conf = float(request.form.get("yolo_conf", "0.25"))
    except ValueError:
        yolo_conf = 0.25
    scene = request.form.get("scene", "traffic_crossing")
    if scene not in {"traffic_crossing", "dwell_and_edge_cases", "occlusion_and_counting"}:
        scene = "traffic_crossing"
    return {
        "detector": detector,
        "tracker": tracker,
        "min_area": min(20000, max(40, min_area)),
        "line_position": min(0.9, max(0.1, line_position)),
        "max_frames": max_frames,
        "yolo_model": yolo_model,
        "yolo_conf": min(0.95, max(0.01, yolo_conf)),
        "scene": scene,
    }


@app.context_processor
def template_helpers() -> dict:
    return {"output_rel": _relative_output}


@app.get("/")
def index() -> str:
    return render_template(
        "index.html",
        recent_runs=_recent_runs(),
        data_catalog=catalog_as_dicts(),
        data_inventory=inventory_local_data(),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "project": "real_time_video_analytics_detection_tracking", "recent_runs": len(_recent_runs(50))}


@app.post("/run-sample")
def run_sample():
    cfg = _parse_config()
    run_id = _run_id(cfg["scene"])
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    generated = generate_synthetic_scene(
        cfg["scene"],
        path=UPLOAD_DIR / f"{run_id}.mp4",
        gt_path=UPLOAD_DIR / f"{run_id}_gt.csv",
        frames=160,
        width=960,
        height=540,
    )
    video = Path(generated["video"])
    process_video(
        video,
        run_name=run_id,
        detector=cfg["detector"],
        tracker=cfg["tracker"],
        min_area=cfg["min_area"],
        line_position=cfg["line_position"],
        max_frames=cfg["max_frames"],
        yolo_model=cfg["yolo_model"],
        yolo_conf=cfg["yolo_conf"],
        ground_truth_csv=Path(generated["ground_truth"]),
    )
    return redirect(url_for("run_detail", run_id=run_id))


@app.post("/analyze")
def analyze_upload():
    cfg = _parse_config()
    uploaded = request.files.get("media")
    if uploaded is None or not uploaded.filename:
        return render_template("index.html", recent_runs=_recent_runs(), data_catalog=catalog_as_dicts(), data_inventory=inventory_local_data(), error="Choose a video or image file first."), 400

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
        return render_template("index.html", recent_runs=_recent_runs(), data_catalog=catalog_as_dicts(), data_inventory=inventory_local_data(), error="Supported files: mp4, avi, mov, mkv, webm, jpg, png, bmp, webp."), 400

    run_id = _run_id("upload")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = secure_filename(uploaded.filename) or f"input{suffix}"
    input_path = UPLOAD_DIR / f"{run_id}_{filename}"
    uploaded.save(input_path)

    if suffix in VIDEO_EXTENSIONS:
        process_video(
            input_path,
            run_name=run_id,
            detector=cfg["detector"],
            tracker=cfg["tracker"],
            min_area=cfg["min_area"],
            line_position=cfg["line_position"],
            max_frames=cfg["max_frames"],
            yolo_model=cfg["yolo_model"],
            yolo_conf=cfg["yolo_conf"],
        )
    else:
        image_detector = "hybrid" if cfg["detector"] == "motion" else cfg["detector"]
        process_image(input_path, run_name=run_id, detector=image_detector, min_area=cfg["min_area"], yolo_model=cfg["yolo_model"], yolo_conf=cfg["yolo_conf"])
    return redirect(url_for("run_detail", run_id=run_id))


@app.get("/runs/<run_id>")
def run_detail(run_id: str) -> str:
    summary = _read_summary(run_id)
    return render_template("result.html", summary=summary, recent_runs=_recent_runs())


@app.get("/api/runs/<run_id>")
def run_api(run_id: str) -> dict:
    return _read_summary(run_id)


@app.get("/outputs/<path:path>")
def output_file(path: str):
    return send_from_directory(OUT_DIR, path)


@app.get("/downloads/<run_id>/<name>")
def download_file(run_id: str, name: str):
    summary = _read_summary(run_id)
    path_value = summary.get("files", {}).get(name)
    rel = _relative_output(path_value)
    if rel is None:
        abort(404)
    return send_from_directory(OUT_DIR, rel, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8012")), debug=False)

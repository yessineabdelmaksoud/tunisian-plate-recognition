"""Web app: one Python process serving the page and running the three models.

    python -m alpr.ui            # then open http://127.0.0.1:8000

Endpoints
* ``POST /api/image``      one image -> every stage (frame, vehicles, plates, OCR input, reading)
* ``POST /api/video``      start processing a video; ``GET /api/video/{id}/stream`` shows annotated
                           frames live (MJPEG), ``/status`` gives progress and the voted plate per vehicle
* ``WS   /api/camera``     webcam frames in, detections out (the page draws them)
* ``GET  /api/results``    measured metrics from ``experiments/`` and the figures
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from alpr.contracts import FrameResult, PlateResult, PlateStatus
from alpr.system import DEFAULT_VEHICLE_MODEL, ROOT, ALPRSystem, Settings, available_vehicle_models
from alpr.vehicle.tracker import PlateVoter
from alpr.visualize import draw_result

STATIC = Path(__file__).parent / "static"
RUNS = ROOT / "runs"
MAX_SIDE_SENT = 1280  # images sent to the browser are downscaled to this; processing uses full size

app = FastAPI(title="Tunisian plate reader")
_system: ALPRSystem | None = None


def system() -> ALPRSystem:
    global _system
    if _system is None:
        _system = ALPRSystem(device=os.environ.get("ALPR_DEVICE") or None)
    return _system


# --- encoding helpers -------------------------------------------------------------------


def data_url(image: np.ndarray | None, max_side: int = MAX_SIDE_SENT, quality: int = 85) -> str | None:
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None


def plate_parts(plate: PlateResult) -> dict:
    """Split the reading for the plate badge: left number, Arabic word, right number."""
    if plate.status is PlateStatus.VALID and plate.plate_format == "ordinary":
        series, _, serial = plate.text.split(" ")
        return {"left": series, "word": "تونس", "right": serial}
    if plate.status is PlateStatus.VALID and plate.plate_format == "rs":
        return {"left": plate.text.split(" ")[0], "word": "", "right": "ن ت"}
    return {"left": plate.text or plate.raw_text or "?", "word": "", "right": ""}


def plate_json(plate: PlateResult, result: FrameResult, stable: str = "") -> dict:
    pb = result.plate_bbox_in_frame(plate)
    return {
        "bbox": [pb.x1, pb.y1, pb.x2, pb.y2],
        "det_conf": round(plate.detection_confidence, 3),
        "raw": plate.raw_text,
        "text": plate.text,
        "stable_text": stable,
        "status": plate.status.value,
        "format": plate.plate_format,
        "ocr_conf": round(plate.ocr_confidence, 3) if plate.ocr_confidence is not None else None,
        "parts": plate_parts(plate),
    }


def result_json(frame: np.ndarray, result: FrameResult, enhanced: np.ndarray | None, settings: Settings,
                images: bool = True) -> dict:
    vehicles = []
    for v in result.vehicles:
        plates = [p for p in result.plates if p.vehicle_id == v.vehicle_id]
        entry = {
            "id": v.vehicle_id, "class": v.vehicle_class.value, "conf": round(v.confidence, 3),
            "bbox": [v.bbox.x1, v.bbox.y1, v.bbox.x2, v.bbox.y2], "track_id": v.track_id,
            "plates": [plate_json(p, result) for p in plates],
        }
        if images:
            entry["crop"] = data_url(v.crop, 480)
            entry["enhanced_crop"] = data_url(v.enhanced_crop, 480)
            for pj, p in zip(entry["plates"], plates):
                pj["crop"] = data_url(p.plate_crop, 320, 92)
                pj["ocr_input"] = data_url(p.ocr_input, 320, 92)
                # The same plate cut from the vehicle as received, before any step (before/after view).
                # Plate boxes are in the vehicle crop's coordinates; crops are always cut from the
                # photo as received, so only vehicle enhancement makes this differ from `crop`.
                pj["crop_received"] = (data_url(p.bbox.crop(v.crop), 320, 92)
                                       if v.enhanced_crop is not None else pj["crop"])
        vehicles.append(entry)
    out = {
        "width": frame.shape[1], "height": frame.shape[0], "settings": settings.to_dict(),
        "timings": {k: round(v, 1) for k, v in result.timings_ms.items()},
        "vehicles": vehicles,
    }
    if images:
        out["annotated"] = data_url(draw_result(frame, result))
        out["original"] = data_url(frame)
        out["enhanced"] = data_url(enhanced)
    return out


def decode_upload(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "This file is not an image OpenCV can read. Use JPG, PNG or BMP.")
    return image


# --- samples ----------------------------------------------------------------------------


def sample_files() -> list[Path]:
    """A few held-out photos to try without uploading (only if the datasets are downloaded)."""
    picks = []
    test_dir = ROOT / "data" / "processed" / "plate_det_v1" / "images" / "test"
    raw = ROOT / "data" / "raw" / "achrafkhazri_labeled-licence-plates-dataset" / "dataset"
    for name in ("kaggle_achrafkhazri_709__101__0__near.jpg", "kaggle_achrafkhazri_709__139__0__near.jpg"):
        if (test_dir / name).exists():
            stem = name.split("__")[1]
            for split in ("train", "test"):
                if (raw / split / f"{stem}.jpg").exists():
                    picks.append(raw / split / f"{stem}.jpg")
    detrac = sorted((ROOT / "data" / "raw" / "nguynttthanh_ua-detrac-yolo").glob("**/test/images/*.jpg"))
    if detrac:
        picks.append(detrac[len(detrac) // 3])
    return picks


# --- routes: image ----------------------------------------------------------------------


def _pick(key: str) -> str:
    models = available_vehicle_models()
    return key if key in models else next(iter(models))


@app.get("/api/info")
def info():
    s = system()
    return {
        "device": "GPU" if (torch.cuda.is_available() and s.device != "cpu") else "CPU",
        "models": {"vehicles": s.vehicle_weights.name, "plates": "plate_yolo11n_v1.pt", "ocr": "ocr_crnn_mixed_v1.pt"},
        "vehicle_models": [{"key": k, "label": label} for k, (label, _) in available_vehicle_models().items()],
        "defaults": {**Settings().to_dict(), "vehicle_model": _pick(DEFAULT_VEHICLE_MODEL)},
        # measured: COCO-pretrained finds vehicles best in close-up and street photos, fine-tuned v1/v2 in
        # traffic-camera video; most Tunisian footage is near or medium distance, so pretrained is the default
        "vehicle_model_by_mode": {"image": _pick("pretrained"), "camera": _pick("pretrained"), "video": _pick("pretrained")},
        "samples": [{"id": i, "name": p.name} for i, p in enumerate(sample_files())],
    }


@app.get("/api/samples/{index}")
def sample(index: int):
    files = sample_files()
    if not 0 <= index < len(files):
        raise HTTPException(404, "No such sample")
    return FileResponse(files[index])


@app.post("/api/image")
async def analyse_image(file: UploadFile | None = File(None), sample_id: int | None = Form(None),
                        settings: str = Form("{}"), compare: bool = Form(False)):
    if file is not None:
        frame = decode_upload(await file.read())
    elif sample_id is not None:
        files = sample_files()
        if not 0 <= sample_id < len(files):
            raise HTTPException(404, "No such sample")
        frame = cv2.imread(str(files[sample_id]))
    else:
        raise HTTPException(400, "Send an image file or a sample id.")
    cfg = Settings.from_dict(json.loads(settings or "{}"))
    result, enhanced = await asyncio.to_thread(system().run, frame, cfg)
    out = result_json(frame, result, enhanced, cfg)
    if compare:
        base_cfg = cfg.all_off()
        base, _ = await asyncio.to_thread(system().run, frame, base_cfg)
        out["baseline"] = result_json(frame, base, None, base_cfg)
    return out


# --- routes: video ----------------------------------------------------------------------


@dataclass
class VideoJob:
    path: Path
    settings: Settings
    total: int = 0
    done: int = 0
    fps_in: float = 25.0
    started: float = field(default_factory=time.time)
    finished: bool = False
    error: str = ""
    stop: bool = False
    latest_jpeg: bytes = b""
    frame_counter: int = 0
    voter: PlateVoter = field(default_factory=PlateVoter)
    out_path: Path | None = None
    plate_reads: int = 0


JOBS: dict[str, VideoJob] = {}


def _run_video(job_id: str) -> None:
    job = JOBS[job_id]
    cap = cv2.VideoCapture(str(job.path))
    try:
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not open this video. Use MP4 (H.264), AVI or MOV.")
        job.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        job.fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        tracker = system().new_tracker(job.settings)
        writer = None
        index = 0
        while not job.stop:
            ok, frame = cap.read()
            if not ok:
                break
            result, _ = system().run(frame, job.settings, tracker=tracker, frame_index=index)
            for p in result.plates:
                v = result.vehicle(p.vehicle_id)
                job.voter.add(v.track_id, p, index, v.vehicle_class.value)
            job.plate_reads += len(result.plates)
            tracked = [v.track_id for v in result.vehicles if v.track_id is not None]
            stable = {t: job.voter.confirmed_text(t) for t in tracked}
            guess = {t: job.voter.text_for(t) for t in tracked}
            annotated = draw_result(frame, result, stable_text=stable, guess_text=guess)
            if writer is None:
                job.out_path = RUNS / "app" / f"{job_id}.mp4"
                job.out_path.parent.mkdir(parents=True, exist_ok=True)
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(job.out_path), cv2.VideoWriter_fourcc(*"mp4v"), job.fps_in, (w, h))
            writer.write(annotated)
            small = annotated
            if max(small.shape[:2]) > 960:
                f = 960 / max(small.shape[:2])
                small = cv2.resize(small, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            job.latest_jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            job.frame_counter += 1
            index += 1
            job.done = index
        if writer is not None:
            writer.release()
    except Exception as exc:  # shown to the user in the page
        job.error = str(exc)
    finally:
        cap.release()
        job.finished = True
        job.path.unlink(missing_ok=True)


@app.post("/api/video")
async def start_video(file: UploadFile = File(...), settings: str = Form("{}")):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
    tmp.write_bytes(await file.read())
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = VideoJob(path=tmp, settings=Settings.from_dict(json.loads(settings or "{}")))
    threading.Thread(target=_run_video, args=(job_id,), daemon=True).start()
    return {"job_id": job_id}


def _job(job_id: str) -> VideoJob:
    if job_id not in JOBS:
        raise HTTPException(404, "This video job does not exist; upload the video again.")
    return JOBS[job_id]


@app.get("/api/video/{job_id}/status")
def video_status(job_id: str):
    job = _job(job_id)
    elapsed = max(1e-6, time.time() - job.started)
    tracks = job.voter.summary()
    for row in tracks:
        votes = job.voter.tracks[row["track_id"]]
        row["crop"] = data_url(votes.best_crop, 240, 90) if votes.best_crop is not None else None
        row["parts"] = _parts_from_text(row["text"])
    return {
        "done": job.done, "total": job.total, "finished": job.finished, "error": job.error,
        "fps": round(job.done / elapsed, 1), "video_fps": round(job.fps_in, 1), "plate_reads": job.plate_reads,
        "tracks": tracks, "download": job.finished and job.out_path is not None and not job.error,
    }


def _parts_from_text(text: str) -> dict:
    bits = text.split(" ")
    if len(bits) == 3 and bits[1] == "TUN":
        return {"left": bits[0], "word": "تونس", "right": bits[2]}
    if len(bits) == 2 and bits[1] == "NT":
        return {"left": bits[0], "word": "", "right": "ن ت"}
    return {"left": text or "?", "word": "", "right": ""}


@app.get("/api/video/{job_id}/stream")
async def video_stream(job_id: str):
    job = _job(job_id)

    async def frames():
        last = -1
        while True:
            if job.frame_counter != last and job.latest_jpeg:
                last = job.frame_counter
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + job.latest_jpeg + b"\r\n"
            if job.finished and last == job.frame_counter:
                break
            await asyncio.sleep(0.03)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/video/{job_id}/stop")
def stop_video(job_id: str):
    _job(job_id).stop = True
    return {"stopping": True}


@app.get("/api/video/{job_id}/download")
def download_video(job_id: str):
    job = _job(job_id)
    if not job.finished or job.out_path is None or not job.out_path.exists():
        raise HTTPException(409, "The annotated video is not ready yet.")
    return FileResponse(job.out_path, media_type="video/mp4", filename=f"plates_{job_id}.mp4")


# --- routes: camera ---------------------------------------------------------------------


@app.websocket("/api/camera")
async def camera(ws: WebSocket):
    await ws.accept()
    tracker = system().new_tracker()
    voter = PlateVoter()
    cfg = Settings()
    model_key = cfg.vehicle_model
    index = 0
    try:
        while True:
            msg = await ws.receive()
            if msg.get("text"):
                cfg = Settings.from_dict(json.loads(msg["text"]).get("settings"))
                if cfg.vehicle_model != model_key:  # switching detector restarts tracking
                    tracker, model_key, voter = system().new_tracker(cfg), cfg.vehicle_model, PlateVoter()
                continue
            data = msg.get("bytes")
            if not data:
                if msg.get("type") == "websocket.disconnect":
                    break
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            result, _ = await asyncio.to_thread(system().run, frame, cfg, tracker, index)
            for p in result.plates:
                v = result.vehicle(p.vehicle_id)
                voter.add(v.track_id, p, index, v.vehicle_class.value)
            out = result_json(frame, result, None, cfg, images=False)
            for v in out["vehicles"]:
                for p in v["plates"]:
                    p["stable_text"] = voter.confirmed_text(v["track_id"])
                    p["guess_text"] = voter.text_for(v["track_id"]) or p["text"] or ""  # best reading so far
            await ws.send_text(json.dumps(out))
            index += 1
    except WebSocketDisconnect:
        pass


# --- routes: results --------------------------------------------------------------------


@app.get("/api/results")
def results():
    exp = ROOT / "experiments"

    def load(path: Path):
        return json.loads(path.read_text()) if path.exists() else None

    figures = []
    for rel, name in (
        ("figures/enhancement_ablation.png", "With and without enhancement, as recorded and dark"),
        ("figures/vehicle_detector_sizes.png", "Model 1: finding vehicles by size"),
        ("vehicle_det/vehicle_yolo11n_v2/results.png", "Model 1 v2 training curves"),
        ("vehicle_det/vehicle_yolo11n_v1/results.png", "Model 1 v1 training curves"),
        ("figures/plate_detector_near_far.png", "Model 2: near and far plates"),
        ("plate_det/plate_yolo11n_v1/results.png", "Model 2 training curves"),
        ("figures/ocr_training_curves.png", "Model 3 training curves"),
        ("figures/ocr_enhancement_ablation.png", "Model 3: plate steps on the reader"),
        ("figures/ocr_examples.png", "Model 3: examples, right and wrong"),
    ):
        if (RUNS / rel).exists():
            figures.append({"url": f"/runs/{rel}", "name": name})
    return {
        "vehicle": load(exp / "vehicle_det" / "comparison_v1.json"),
        "ablation": load(exp / "ablation" / "enhancement_v1.json"),
        "plate_det": load(exp / "plate_det" / "plate_yolo11n_v1.json"),
        "ocr": {m: load(exp / "ocr" / f"crnn_{m}_v1.json") for m in ("real", "synth", "mixed")},
        "figures": figures,
    }


# --- static files -----------------------------------------------------------------------


class RevalidatedFiles(StaticFiles):
    """The page's own files with ``Cache-Control: no-cache``: the browser still reuses its copy while
    the ETag is unchanged, but picks up a new version of the page at once instead of guessing."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


if RUNS.exists():
    app.mount("/runs", StaticFiles(directory=RUNS), name="runs")
app.mount("/", RevalidatedFiles(directory=STATIC, html=True), name="static")

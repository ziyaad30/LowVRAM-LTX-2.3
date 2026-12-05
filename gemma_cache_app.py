from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from studio.gemma_cache_engine_v23 import LTX23BetaEngine
from studio.gemma_cache_i2v_engine_v23 import LTX23BetaI2VEngine
from studio.management.settings import DEFAULT_SETTINGS, OUTPUT_DIR, ROOT, SETTINGS_PATH, UPLOAD_DIR

app = Flask(__name__, template_folder=str(ROOT / "studio" / "templates"), static_folder=str(ROOT / "studio" / "static"))
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
engine = LTX23BetaEngine()
i2v_engine = LTX23BetaI2VEngine()
jobs: dict[str, dict[str, Any]] = {}
job_events: dict[str, Queue] = {}
job_cancel: dict[str, threading.Event] = {}
jobs_lock = threading.Lock()
system_monitor_lock = threading.Lock()
nvml_handle = None
nvml_error = None


def load_settings() -> dict[str, Any]:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.is_file():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                settings.update({
                    key: str(value).strip()
                    for key, value in data.items()
                    if key in DEFAULT_SETTINGS and value is not None and str(value).strip()
                })
        except (OSError, json.JSONDecodeError):
            app.logger.warning("Ignoring unreadable gemma_cache_settings.json")
    return settings


def save_settings(data: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def publish(job_id: str, event: dict[str, Any]) -> None:
    with jobs_lock:
        queue = job_events.get(job_id)
    if queue is not None:
        queue.put(event)


def run_job(job_id: str, payload: dict[str, Any]) -> None:
    try:
        with jobs_lock:
            jobs[job_id]["status"] = "running"
        publish(job_id, {"type": "status", "status": "running"})
        def report_progress(data):
            with jobs_lock:
                jobs[job_id]["progress"] = data
            publish(job_id, {"type": "progress", **data})

        selected_engine = i2v_engine if str(payload.get("mode", "t2v")).lower() == "i2v" else engine
        result = selected_engine.generate(
            payload,
            load_settings(),
            report_progress,
            job_cancel[job_id],
        )
        with jobs_lock:
            jobs[job_id].update(status="completed", result=result)
        publish(job_id, {"type": "complete", "result": result})
    except Exception as exc:
        if type(exc).__name__ == "LTX2GenerationCancelled":
            with jobs_lock:
                jobs[job_id].update(status="cancelled")
            publish(job_id, {"type": "cancelled"})
            return
        app.logger.exception("Generation job %s failed", job_id)
        message = f"{type(exc).__name__}: {exc}"
        with jobs_lock:
            jobs[job_id].update(status="failed", error=message)
        publish(job_id, {"type": "error", "error": message})


@app.get("/")
def index():
    return render_template("gemma_cache_index.html")


@app.get("/api/system")
def api_system():
    try:
        import psutil
        memory = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=None)
    except ImportError:
        return jsonify({"error": "System monitor dependency missing. Install requirements.txt."}), 503

    gpu = {"available": False, "error": "NVIDIA telemetry unavailable"}
    global nvml_handle, nvml_error
    with system_monitor_lock:
        if nvml_handle is None and nvml_error is None:
            try:
                import pynvml
                pynvml.nvmlInit()
                nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as exc:
                nvml_error = f"{type(exc).__name__}: {exc}"

        if nvml_handle is not None:
            try:
                import pynvml
                gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
                gpu = {
                    "available": True,
                    "used_mb": round(gpu_memory.used / (1024 * 1024)),
                    "total_mb": round(gpu_memory.total / (1024 * 1024)),
                    "percent": round((gpu_memory.used / gpu_memory.total) * 100, 1),
                }
            except Exception as exc:
                gpu = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        elif nvml_error:
            gpu = {"available": False, "error": nvml_error}

        if not gpu["available"]:
            try:
                import torch
                if torch.cuda.is_available():
                    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                    used_bytes = total_bytes - free_bytes
                    gpu = {
                        "available": True,
                        "used_mb": round(used_bytes / (1024 * 1024)),
                        "total_mb": round(total_bytes / (1024 * 1024)),
                        "percent": round((used_bytes / total_bytes) * 100, 1),
                        "source": "CUDA",
                    }
            except Exception as exc:
                gpu = {
                    "available": False,
                    "error": f"NVML: {nvml_error}; CUDA: {type(exc).__name__}: {exc}",
                }

    return jsonify({
        "gpu": gpu,
        "ram": {
            "used_mb": round(memory.used / (1024 * 1024)),
            "total_mb": round(memory.total / (1024 * 1024)),
            "percent": round(memory.percent, 1),
        },
        "cpu_percent": round(cpu_percent, 1),
    })


@app.get("/api/status")
def api_status():
    with jobs_lock:
        active_job = next(
            (
                {
                    "id": job["id"],
                    "status": job["status"],
                    "progress": job.get("progress"),
                }
                for job in reversed(list(jobs.values()))
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
    engine_ready = engine._ready if active_job else engine.is_ready(load_settings())
    return jsonify({
        "application": "LTX-2.3 Gemma Cache Test Copy",
        "engine_ready": engine_ready,
        "engine_message": engine.status_message(),
        "settings": load_settings(),
        "active_job": active_job,
        "conditioning_cache": engine.conditioning_cache_status(),
    })


@app.post("/api/settings")
def api_save_settings():
    payload = request.get_json(silent=True) or {}
    allowed = {
        "gguf_path",
        "gemma_model_path",
        "connector_path",
        "video_vae_path",
        "audio_vae_path",
    }
    settings = {key: str(payload.get(key, "")).strip() for key in allowed}
    save_settings(settings)
    return jsonify({"saved": True, "settings": settings})


@app.get("/outputs/<path:filename>")
def api_output_file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, conditional=True)


@app.post("/api/upload-image")
def api_upload_image():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose an image to upload."}), 400
    try:
        from PIL import Image
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        image_id = uuid.uuid4().hex
        image_path = UPLOAD_DIR / (image_id + ".png")
        with Image.open(uploaded.stream) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                return jsonify({"error": "Use a PNG, JPG, or WebP image."}), 400
            source.convert("RGB").save(image_path, format="PNG", optimize=True)
        return jsonify({"image_path": str(image_path), "filename": uploaded.filename})
    except Exception as exc:
        return jsonify({"error": "Could not read image: " + type(exc).__name__ + ": " + str(exc)}), 400


@app.post("/api/generate")
def api_generate():
    with jobs_lock:
        active_job = next(
            (
                job for job in jobs.values()
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
    if active_job is not None:
        return jsonify({
            "error": "A generation is already in progress. Wait for it to finish or stop it before starting another.",
            "code": "generation_busy",
            "active_job_id": active_job["id"],
            "status": active_job["status"],
        }), 409

    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode", "t2v")).lower()
    if mode not in {"t2v", "i2v"}:
        return jsonify({"error": "Generation mode must be t2v or i2v."}), 400
    selected_engine = i2v_engine if mode == "i2v" else engine
    if not selected_engine.is_ready(load_settings()):
        return jsonify({
            "error": selected_engine.status_message(),
            "code": "engine_not_ready",
        }), 503

    payload["mode"] = mode
    if mode == "i2v":
        image_path = Path(str(payload.get("image_path", "")).strip()).expanduser().resolve()
        if not image_path.is_file() or image_path.parent != UPLOAD_DIR.resolve():
            return jsonify({"error": "Upload a reference image before starting I2V."}), 400
        try:
            strength = float(payload.get("strength", 1.0))
        except (TypeError, ValueError):
            return jsonify({"error": "Image strength must be between 0 and 1."}), 400
        if not 0.0 <= strength <= 1.0:
            return jsonify({"error": "Image strength must be between 0 and 1."}), 400
        payload["image_path"] = str(image_path)
        payload["strength"] = strength
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Enter a prompt first."}), 400
    try:
        steps = int(payload.get("steps", 8))
    except (TypeError, ValueError):
        return jsonify({"error": "Sampling steps must be a positive integer."}), 400
    if steps < 1:
        return jsonify({"error": "Sampling steps must be a positive integer."}), 400
    payload["steps"] = steps

    job_id = uuid.uuid4().hex
    with jobs_lock:
        active_job = next(
            (
                job for job in jobs.values()
                if job["status"] in {"queued", "running", "cancelling"}
            ),
            None,
        )
        if active_job is not None:
            return jsonify({
                "error": "A generation is already in progress. Wait for it to finish or stop it before starting another.",
                "code": "generation_busy",
                "active_job_id": active_job["id"],
                "status": active_job["status"],
            }), 409

        jobs[job_id] = {"id": job_id, "status": "queued", "progress": None, "mode": mode}
        job_events[job_id] = Queue()
        job_cancel[job_id] = threading.Event()

    worker = threading.Thread(
        target=run_job,
        args=(job_id, payload),
        daemon=True,
        name=f"ltx23-gemma-cache-job-{job_id[:8]}",
    )
    worker.start()
    return jsonify({"job_id": job_id, "status": "queued"})


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        cancel_event = job_cancel.get(job_id)
        if job is None or cancel_event is None:
            return jsonify({"error": "Unknown generation job."}), 404
        if job["status"] in {"completed", "failed", "cancelled"}:
            return jsonify({"status": job["status"], "cancelled": False})
        cancel_event.set()
        job["status"] = "cancelling"
    publish(job_id, {"type": "status", "status": "cancelling"})
    return jsonify({"status": "cancelling", "cancelled": True})


@app.get("/api/jobs/<job_id>")
def api_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Unknown generation job."}), 404
    return jsonify(job)


@app.get("/api/jobs/<job_id>/events")
def api_job_events(job_id: str):
    with jobs_lock:
        queue = job_events.get(job_id)
    if queue is None:
        return jsonify({"error": "Unknown generation job."}), 404

    def stream():
        while True:
            try:
                event = queue.get(timeout=20)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in {"complete", "error", "cancelled"}:
                    break
            except Empty:
                yield ": keep-alive\n\n"

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7862, threaded=True, debug=False)

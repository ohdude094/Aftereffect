#!/usr/bin/env python3
"""
FX Studio Backend — Veo 3.1 Video Generator Server
=================================================
Serves the frontend (afterfx-studio.html) and proxies generation requests
to the Google Gemini / Veo 3.1 API.

Run:
    pip install -r requirements.txt
    python server.py

Then open http://localhost:5555 in your browser (or open afterfx-studio.html
via a local static server and point it to localhost:5555).
"""

import os
import re
import json
import uuid
import base64
import time
import threading
from pathlib import Path
from io import BytesIO

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

# google-genai unified SDK (install with: pip install google-genai)
from google import genai
from google.genai import types

# ── Configuration ────────────────────────────────────────────────────────────
JOBS_DIR = Path("jobs")
JOBS_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
CORS(app)  # allow all origins (file://, localhost, etc.)

# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_data_url(data_url: str):
    """Parse data:image/png;base64,AAA... into (mime_type, raw_bytes)."""
    if not data_url:
        return None, None
    m = re.match(r"data:([^;]+);base64,(.+)", data_url)
    if m:
        return m.group(1), base64.b64decode(m.group(2))
    # Fallback: treat as raw base64
    try:
        return "application/octet-stream", base64.b64decode(data_url)
    except Exception:
        return None, None


def make_image(data_url: str):
    """Build a google.genai.types.Image from a base64 data URL."""
    mime, data = parse_data_url(data_url)
    if data is None:
        return None
    return types.Image(mime_type=mime or "image/png", data=data)


def make_video(raw_b64: str):
    """Build a google.genai.types.Video from raw base64 bytes (no data URL prefix)."""
    data = base64.b64decode(raw_b64)
    return types.Video(mime_type="video/mp4", data=data)


def save_meta(job_id: str, meta: dict):
    path = JOBS_DIR / job_id / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta), encoding="utf-8")


def load_meta(job_id: str) -> dict:
    path = JOBS_DIR / job_id / "meta.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"status": "unknown", "progress": 0, "message": "Job not found", "error": None}


# ── Background worker ────────────────────────────────────────────────────────

def generation_worker(job_id: str, payload: dict):
    """Run the Veo generation + polling loop in a background thread."""
    job_folder = JOBS_DIR / job_id
    job_folder.mkdir(parents=True, exist_ok=True)

    def update(status, progress, message, error=None):
        save_meta(job_id, {
            "status": status,
            "progress": progress,
            "message": message,
            "error": error,
        })

    try:
        api_key = payload.get("api_key", "").strip()
        if not api_key:
            raise ValueError("API key is required. Get one at https://aistudio.google.com/apikey")

        client = genai.Client(api_key=api_key)

        mode = payload.get("mode", "text")
        prompt = payload.get("prompt", "")
        model = payload.get("model", "veo-3.1-generate-preview")
        aspect_ratio = payload.get("aspect_ratio", "16:9")
        resolution = payload.get("resolution", "720p")
        duration = str(payload.get("duration", "8"))

        # Common config
        config_kwargs = {
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration_seconds": duration,
        }

        image = None
        video = None
        last_frame = None
        reference_images = None

        if mode == "text":
            pass  # prompt only

        elif mode == "image":
            img_b64 = payload.get("start_image")
            if not img_b64:
                raise ValueError("Upload a starting frame for Image-to-Video.")
            image = make_image(img_b64)

        elif mode == "reference":
            refs = payload.get("ref_images", [])
            if not refs:
                raise ValueError("Upload at least one reference image.")
            reference_images = []
            for ref_b64 in refs[:3]:  # Veo 3.1 accepts up to 3
                img = make_image(ref_b64)
                if img:
                    reference_images.append(
                        types.VideoGenerationReferenceImage(
                            image=img,
                            reference_type="asset",
                        )
                    )
            if reference_images:
                config_kwargs["reference_images"] = reference_images

        elif mode == "interpolation":
            first_b64 = payload.get("start_image")
            last_b64 = payload.get("last_image")
            if not first_b64 or not last_b64:
                raise ValueError("Upload both first and last frames for interpolation.")
            image = make_image(first_b64)
            last_frame = make_image(last_b64)
            if last_frame:
                config_kwargs["last_frame"] = last_frame

        elif mode == "extension":
            video_b64 = payload.get("video_b64")
            if not video_b64:
                raise ValueError("Upload a Veo-generated video to extend.")
            video = make_video(video_b64)
            # Extension only supports 720p per official docs
            config_kwargs["resolution"] = "720p"

        else:
            raise ValueError(f"Unsupported mode: {mode}")

        config = types.GenerateVideosConfig(**config_kwargs) if config_kwargs else None

        update("running", 5, f"Submitting job to {model}…")

        # ── Submit ───────────────────────────────────────────────────────────
        kwargs = {"model": model, "prompt": prompt}
        if image:
            kwargs["image"] = image
        if video:
            kwargs["video"] = video
        if config:
            kwargs["config"] = config

        operation = client.models.generate_videos(**kwargs)

        # ── Poll ─────────────────────────────────────────────────────────────
        ticks = 0
        while not operation.done:
            ticks += 1
            progress = min(5 + ticks * 4, 90)
            update("running", progress, "Generating video on Veo servers…")
            time.sleep(10)
            operation = client.operations.get(operation)

        update("running", 95, "Downloading finished video…")

        # ── Download / save ──────────────────────────────────────────────────
        generated = operation.response.generated_videos[0]
        video_obj = generated.video
        video_path = job_folder / "video.mp4"

        saved = False
        # Strategy 1: built-in .save() method (older SDK style)
        if hasattr(video_obj, "save"):
            try:
                video_obj.save(str(video_path))
                saved = True
            except Exception:
                pass

        # Strategy 2: raw bytes attribute
        if not saved and hasattr(video_obj, "video_bytes") and video_obj.video_bytes:
            try:
                video_path.write_bytes(video_obj.video_bytes)
                saved = True
            except Exception:
                pass

        # Strategy 3: client.files.download with path
        if not saved:
            try:
                client.files.download(file=video_obj, path=str(video_path))
                saved = True
            except Exception:
                pass

        if not saved:
            raise RuntimeError("Unable to download video from Gemini API.")

        update("done", 100, "Video ready")

    except Exception as exc:
        err_text = str(exc)
        update("error", 0, f"Error: {err_text}", error=err_text)


# ── HTTP Routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend HTML if present in the working directory."""
    html = Path("afterfx-studio.html")
    if html.exists():
        return send_from_directory(".", "afterfx-studio.html")
    return (
        "<h1>FX Studio Backend is running</h1>"
        "<p>Place <code>afterfx-studio.html</code> in this directory and refresh.</p>"
    )


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "status": "server online"})


@app.route("/api/generate", methods=["POST"])
def generate():
    payload = request.get_json(force=True)
    job_id = str(uuid.uuid4())
    t = threading.Thread(target=generation_worker, args=(job_id, payload), daemon=True)
    t.start()
    return jsonify({"job_id": job_id})


@app.route("/api/job/<job_id>", methods=["GET"])
def job_status(job_id):
    meta = load_meta(job_id)
    return jsonify(meta)


@app.route("/api/job/<job_id>/video", methods=["GET"])
def job_video(job_id):
    video_path = JOBS_DIR / job_id / "video.mp4"
    if video_path.exists():
        return send_file(str(video_path), mimetype="video/mp4")
    return jsonify({"error": "Video not found"}), 404


# ── Entrypoint ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" FX Studio Server — http://localhost:5555")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5555, threaded=True)

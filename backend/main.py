"""Experimental, local-only Wan 2.1 I2V backend. No synthetic/fallback video path."""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CLIPFORGE_DATA_DIR", str(BASE_DIR / "data"))).resolve()
MAX_IMAGE_BYTES = int(os.environ.get("CLIPFORGE_MAX_IMAGE_BYTES", str(20 * 1024 * 1024)))
MAX_TOTAL_UPLOAD_BYTES = int(os.environ.get("CLIPFORGE_MAX_TOTAL_UPLOAD_BYTES", str(100 * 1024 * 1024)))
MAX_DURATION_SECONDS = min(1800, int(os.environ.get("CLIPFORGE_MAX_DURATION_SECONDS", "1800")))
MODEL_ID = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
TTS_MODEL_ID = "hexgrad/Kokoro-82M"
VOICE_IDS = {"female": "pf_dora", "male": "pm_alex"}
MAX_NARRATION_CHARS = 10_000
FPS = 16
SEGMENT_SECONDS = 10
MODEL_CHUNK_SECONDS = 5  # Wan 2.1 examples document 81 frames (~5s at 16 fps); stay within that supported pattern.
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("clipforge_backend")

app = FastAPI(title="ClipForge experimental local I2V backend", version="0.1.0")
work_queue: queue.Queue[str] = queue.Queue()
worker_started = False
worker_lock = threading.Lock()
model_lock = threading.Lock()
_model: Any = None
_tts_pipeline: Any = None
_tts_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_dir(job_id: str) -> Path:
    # Only generated UUIDs are accepted, so client paths can never escape DATA_DIR.
    if not job_id or any(c not in "0123456789abcdef-" for c in job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    path = DATA_DIR / job_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="Job not found")
    return path


def save_state(directory: Path, state: dict[str, Any]) -> None:
    tmp = directory / "state.json.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(directory / "state.json")


def read_state(directory: Path) -> dict[str, Any]:
    try:
        return json.loads((directory / "state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="Job state unavailable")


def public_state(state: dict[str, Any], job_id: str) -> dict[str, Any]:
    return {key: state.get(key) for key in (
        "job_id", "status", "completed_segments", "total_segments", "message", "video_url"
    )} | {"job_id": job_id}


def _load_model() -> Any:
    """Load the official Diffusers image-to-video pipeline on CUDA; never use a mock in production."""
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from transformers import CLIPVisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; this backend requires a CUDA-capable GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    log.info("Loading %s (first run downloads large model weights); dtype=%s", MODEL_ID, dtype)
    encoder = CLIPVisionModel.from_pretrained(
        MODEL_ID, subfolder="image_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID, image_encoder=encoder, vae=vae, torch_dtype=dtype
    )
    # Keep weights largely in host RAM and move submodules as needed; still GPU-intensive.
    pipe.enable_model_cpu_offload()
    return pipe


def get_model() -> Any:
    global _model
    if _model is None:
        with model_lock:
            if _model is None:
                _model = _load_model()
    return _model


def model_frames(image: Image.Image, prompt: str, num_frames: int, height: int, width: int) -> list[Any]:
    import torch
    pipe = get_model()
    with torch.inference_mode():
        result = pipe(
            image=image,
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, deformed, static, poorly drawn",
            height=height,
            width=width,
            num_frames=num_frames,
            guidance_scale=5.0,
        )
    frames = result.frames[0]
    if len(frames) < num_frames:
        raise RuntimeError(f"Model returned {len(frames)} frames; expected at least {num_frames}")
    return frames


def frame_to_pil(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    # Diffusers normally returns a list of PIL frames; support numpy output too.
    import numpy as np
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255 if arr.max(initial=0) <= 1 else 1), 0, 255).astype("uint8")
    return Image.fromarray(arr).convert("RGB")


def make_video(directory: Path, prompts: list[str], duration: int, image_paths: list[str],
               update: Any = None) -> None:
    """Generate one scene per supplied image, serial 10s chunks, then stitch exact-duration MP4."""
    import math
    import torch
    from diffusers.utils import export_to_video

    mod = 16  # Wan VAE/transformer spatial alignment from the published Diffusers example.
    max_area = 480 * 832
    segment_files: list[Path] = []
    concat_list = directory / "concat.txt"
    # Every image receives a positive, approximately equal duration; count is bounded by
    # requested whole seconds, upload byte limits and configured max duration. Model inference
    # chunks are capped at 5s (81 frames) based on the published Wan 2.1 example.
    base, remainder = divmod(duration, len(image_paths))
    scene_seconds = [base + (1 if i < remainder else 0) for i in range(len(image_paths))]
    total_segments = sum(math.ceil(seconds / MODEL_CHUNK_SECONDS) for seconds in scene_seconds)
    completed = 0
    generated_seconds = 0
    logical_total = math.ceil(duration / SEGMENT_SECONDS)

    for scene_idx, (path, prompt, scene_duration) in enumerate(zip(image_paths, prompts, scene_seconds)):
        with Image.open(directory / path) as original:
            source = original.convert("RGB")
        aspect = source.height / source.width
        height = max(mod, round(math.sqrt(max_area * aspect)) // mod * mod)
        width = max(mod, round(math.sqrt(max_area / aspect)) // mod * mod)
        image = source.resize((width, height), Image.Resampling.LANCZOS)
        chunks = math.ceil(scene_duration / MODEL_CHUNK_SECONDS)
        for chunk_idx in range(chunks):
            seconds = min(MODEL_CHUNK_SECONDS, scene_duration - chunk_idx * MODEL_CHUNK_SECONDS)
            target_frames = seconds * FPS
            # Wan temporal compression uses 4n+1 frame counts. Generate next legal length,
            # then trim with ffmpeg to exact requested frame count.
            generated_frames = max(5, math.ceil((target_frames - 1) / 4) * 4 + 1)
            frames = model_frames(image, prompt, generated_frames, height, width)
            segment = directory / f"scene_{scene_idx:03d}_chunk_{chunk_idx:03d}.mp4"
            export_to_video([frame_to_pil(f) for f in frames], str(segment), fps=FPS)
            if not segment.exists() or segment.stat().st_size == 0:
                raise RuntimeError("Diffusers frame export did not produce a video segment")
            trimmed = directory / f"trimmed_{completed:04d}.mp4"
            run_ffmpeg(["-i", str(segment), "-frames:v", str(target_frames), "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags",
                        "+faststart", str(trimmed)])
            segment.unlink(missing_ok=True)
            segment_files.append(trimmed)
            # Within a scene, continuation begins from the last generated frame. At the next
            # scene, its supplied image starts the new scene. This attempts continuity; no guarantee.
            image = frame_to_pil(frames[-1]).resize((width, height), Image.Resampling.LANCZOS)
            completed += 1
            generated_seconds += seconds
            if update:
                # Android contract counts logical 10-second segments, not 5-second model chunks.
                logical_done = min(logical_total, generated_seconds // SEGMENT_SECONDS)
                update(logical_done, logical_total, completed, total_segments)
            del frames
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    concat_list.write_text("".join(f"file '{p.name}'\n" for p in segment_files), encoding="utf-8")
    final = directory / "final.mp4"
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-frames:v",
                str(duration * FPS), "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(final)])
    if not final.is_file() or final.stat().st_size == 0:
        raise RuntimeError("ffmpeg completed without producing a non-empty final MP4")
    for p in segment_files:
        p.unlink(missing_ok=True)
    concat_list.unlink(missing_ok=True)


def run_ffmpeg(args: list[str]) -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH")
    proc = subprocess.run([exe, "-y", *args], capture_output=True, text=True, timeout=7200)
    if proc.returncode:
        detail = (proc.stderr or proc.stdout)[-3000:]
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {detail}")


def get_tts_pipeline() -> Any:
    """Load Kokoro PT-BR locally on CPU by default; no hosted inference/API."""
    global _tts_pipeline
    if _tts_pipeline is None:
        with _tts_lock:
            if _tts_pipeline is None:
                try:
                    from kokoro import KPipeline
                except ImportError as exc:
                    raise RuntimeError("Narration requires the optional local Kokoro dependency; install requirements-tts.txt") from exc
                log.info("Loading local PT-BR TTS model %s", TTS_MODEL_ID)
                _tts_pipeline = KPipeline(lang_code="p", repo_id=TTS_MODEL_ID)
    return _tts_pipeline


def render_narration(directory: Path, text: str, voice: str, duration: int) -> None:
    """Synthesize Portuguese narration locally and mux it into the generated MP4."""
    import numpy as np
    import soundfile as sf

    pipeline = get_tts_pipeline()
    audio_parts = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=VOICE_IDS[voice], speed=1.0):
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size:
            audio_parts.append(samples)
    if not audio_parts:
        raise RuntimeError("Kokoro produced no narration audio")
    samples = np.concatenate(audio_parts)
    if not np.isfinite(samples).all():
        raise RuntimeError("Kokoro produced invalid narration samples")
    narration = directory / "narration.wav"
    sf.write(str(narration), samples, 24000, subtype="PCM_16")
    muxed = directory / "narrated.mp4"
    run_ffmpeg(["-i", str(directory / "final.mp4"), "-i", str(narration), "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", str(duration),
                "-movflags", "+faststart", str(muxed)])
    if not muxed.is_file() or muxed.stat().st_size == 0:
        raise RuntimeError("ffmpeg completed without producing a narrated MP4")
    muxed.replace(directory / "final.mp4")
    narration.unlink(missing_ok=True)


def process_job(job_id: str) -> None:
    directory = DATA_DIR / job_id
    try:
        state = read_state(directory)
        state.update(status="running", message="Loading model or generating video; this may take a long time.", started_at=utc_now())
        save_state(directory, state)
        def progress(done: int, total: int, chunks_done: int, chunks_total: int) -> None:
            state.update(completed_segments=done, total_segments=total,
                         completed_model_chunks=chunks_done, total_model_chunks=chunks_total,
                         message=f"Generated {done} of {total} logical 10-second segments ({chunks_done}/{chunks_total} model chunks).")
            save_state(directory, state)
        make_video(directory, state["image_prompts"], state["duration_seconds"], state["image_files"], progress)
        if state.get("narration_text"):
            render_narration(directory, state["narration_text"], state["narration_voice"], state["duration_seconds"])
        state.update(status="completed", completed_segments=state["total_segments"],
                     completed_model_chunks=state["total_model_chunks"],
                     message="Video generation completed.", video_url=f"/jobs/{job_id}/video", finished_at=utc_now())
        save_state(directory, state)
    except Exception as exc:
        log.exception("Job %s failed", job_id)
        try:
            state = read_state(directory)
            state.update(status="failed", message=f"Generation failed: {str(exc)[:1000]}", finished_at=utc_now())
            save_state(directory, state)
        except Exception:
            log.exception("Could not persist failure for job %s", job_id)


def worker_loop() -> None:
    while True:
        job_id = work_queue.get()
        try:
            process_job(job_id)
        finally:
            work_queue.task_done()


@app.on_event("startup")
def start_worker() -> None:
    global worker_started
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with worker_lock:
        if not worker_started:
            threading.Thread(target=worker_loop, name="clipforge-serial-gpu-worker", daemon=True).start()
            worker_started = True
    # On restart, mark previously active jobs failed instead of pretending to resume them.
    for path in DATA_DIR.iterdir():
        sf = path / "state.json"
        if path.is_dir() and sf.is_file():
            try:
                state = json.loads(sf.read_text(encoding="utf-8"))
                if state.get("status") in ("queued", "running"):
                    state.update(status="failed", message="Server restarted; interrupted generation is not resumed.", finished_at=utc_now())
                    save_state(path, state)
            except Exception:
                log.exception("Could not inspect job state in %s", path)


@app.post("/jobs")
async def create_job(
    image: list[UploadFile] | None = File(None, description="One or more images; repeat this field"),
    images: list[UploadFile] | None = File(None, description="Alias for repeated image uploads"),
    prompt: str = Form(...), duration_seconds: int = Form(...), segment_seconds: int = Form(...),
    image_prompts: str | None = Form(None, description="Optional JSON string array, one prompt per image"),
    narration_text: str | None = Form(None, description="Optional PT-BR voiceover text (Kokoro local TTS)"),
    narration_voice: str | None = Form(None, description="female or male PT-BR voice; required with narration_text"),
    lip_sync: bool = Form(False, description="Not implemented; true requests are rejected"),
) -> dict[str, str]:
    if lip_sync:
        raise HTTPException(status_code=422, detail="lip_sync is not implemented; narration is audio-only and does not animate mouths")
    if narration_text is not None:
        narration_text = narration_text.strip()
        if not narration_text or len(narration_text) > MAX_NARRATION_CHARS:
            raise HTTPException(status_code=422, detail=f"narration_text must contain 1 to {MAX_NARRATION_CHARS} characters")
        if narration_voice not in VOICE_IDS:
            raise HTTPException(status_code=422, detail="narration_voice must be 'female' or 'male' when narration_text is provided")
    elif narration_voice is not None:
        raise HTTPException(status_code=422, detail="narration_voice requires narration_text")
    if segment_seconds != SEGMENT_SECONDS:
        raise HTTPException(status_code=422, detail="segment_seconds must be 10")
    if not 1 <= duration_seconds <= MAX_DURATION_SECONDS:
        raise HTTPException(status_code=422, detail=f"duration_seconds must be between 1 and {MAX_DURATION_SECONDS}")
    prompt = prompt.strip()
    if not prompt or len(prompt) > 2000:
        raise HTTPException(status_code=422, detail="prompt must contain 1 to 2000 characters")
    if image and images:
        raise HTTPException(status_code=422, detail="Use either repeated 'image' or repeated 'images' fields, not both")
    uploads = image or images or []
    if not uploads:
        raise HTTPException(status_code=422, detail="At least one image is required (field 'image' or 'images')")
    # Each image gets >=1 second in the final clip. This is a feasibility limit, not a fixed app count.
    if len(uploads) > duration_seconds:
        raise HTTPException(status_code=422, detail="Image count cannot exceed duration_seconds; each image needs at least one second")
    per_image_prompts = [prompt] * len(uploads)
    if image_prompts:
        try:
            parsed = json.loads(image_prompts)
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="image_prompts must be a JSON array of strings")
        if not isinstance(parsed, list) or len(parsed) != len(uploads) or any(not isinstance(x, str) or not x.strip() or len(x) > 2000 for x in parsed):
            raise HTTPException(status_code=422, detail="image_prompts must have one non-empty string (max 2000 chars) per image")
        per_image_prompts = [x.strip() for x in parsed]
    prepared: list[bytes] = []
    total_bytes = 0
    for uploaded in uploads:
        if uploaded.content_type not in ("image/jpeg", "image/png", "image/webp"):
            raise HTTPException(status_code=415, detail="Every upload must be a JPEG, PNG, or WebP image")
        raw = await uploaded.read(MAX_IMAGE_BYTES + 1)
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Each image must be non-empty and at most {MAX_IMAGE_BYTES} bytes")
        total_bytes += len(raw)
        if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Combined uploads exceed {MAX_TOTAL_UPLOAD_BYTES} bytes")
        try:
            from io import BytesIO
            with Image.open(BytesIO(raw)) as im:
                im.verify()
            with Image.open(BytesIO(raw)) as im:
                if im.width < 64 or im.height < 64 or im.width * im.height > 40_000_000:
                    raise HTTPException(status_code=422, detail="Each image must be at least 64x64 and at most 40 megapixels")
        except UnidentifiedImageError:
            raise HTTPException(status_code=415, detail="An uploaded file is not a valid supported image")
        except OSError:
            raise HTTPException(status_code=415, detail="An uploaded image is corrupt or unsupported")
        prepared.append(raw)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    job_id = str(uuid.uuid4())
    directory = DATA_DIR / job_id
    directory.mkdir()
    image_files = []
    for idx, raw in enumerate(prepared):
        name = f"input_{idx:04d}"
        (directory / name).write_bytes(raw)
        image_files.append(name)
    # Subdivide duration evenly between image scenes; remainder seconds go to earlier images.
    base, remainder = divmod(duration_seconds, len(image_files))
    scene_seconds = [base + (1 if i < remainder else 0) for i in range(len(image_files))]
    total_model_chunks = sum((sec + MODEL_CHUNK_SECONDS - 1) // MODEL_CHUNK_SECONDS for sec in scene_seconds)
    total_segments = (duration_seconds + SEGMENT_SECONDS - 1) // SEGMENT_SECONDS
    state = {"job_id": job_id, "status": "queued", "completed_segments": 0,
             "total_segments": total_segments, "completed_model_chunks": 0, "total_model_chunks": total_model_chunks, "message": "Queued for the single GPU worker.",
             "video_url": None, "prompt": prompt, "image_prompts": per_image_prompts,
             "image_files": image_files, "duration_seconds": duration_seconds,
             "segment_seconds": SEGMENT_SECONDS, "narration_text": narration_text,
             "narration_voice": narration_voice, "lip_sync": False, "created_at": utc_now()}
    save_state(directory, state)
    work_queue.put(job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return public_state(read_state(job_dir(job_id)), job_id)


@app.get("/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    directory = job_dir(job_id)
    state = read_state(directory)
    if state.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Video is not completed")
    video = directory / "final.mp4"
    if not video.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(video, media_type="video/mp4", filename=f"clipforge-{job_id}.mp4")

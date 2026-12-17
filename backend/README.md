# ClipForge experimental local video-generation backend

This is an **experimental, self-hosted backend**, not a mock photo-zoom effect. Optional Portuguese-Brazil narration uses local Kokoro TTS (female or male preset voice) and muxes the resulting speech into the MP4. Narration is audio-only; lip-sync is not implemented and requests asking for it are rejected. Successful jobs run the open-weight **Wan-AI/Wan2.1-I2V-14B-480P-Diffusers** image-to-video model through Hugging Face Diffusers on the operator's CUDA GPU, export actual model-generated frames, and use local `ffmpeg` to trim/stitch H.264 MP4 output. If the model, CUDA, or ffmpeg fails, the job is marked `failed`; it never substitutes a still image or fabricated clip.

## Cost, hardware, privacy, and limits

- No paid inference API, subscription, or commercial cloud is used or required. Model weights and free software run on hardware you control.
- This is **not guaranteed to be zero-cost**: GPU hardware, electricity, storage, bandwidth for the initial model download, and possible cooling/maintenance cost money. First use downloads very large model weights from Hugging Face.
- The requested 14B model is demanding. A CUDA-capable NVIDIA GPU with substantial VRAM and host RAM is required; CPU offload reduces pressure but does not make this a phone workload. The model's true workable minimum depends on GPU, drivers, memory, software versions and settings. No minimum/phone compatibility is promised. A phone by itself is not assumed capable; test on the intended host.
- Rendering can take a long time, especially for 10-second scenes and several images. Only one GPU job runs at a time to avoid competing inference jobs and reduce OOM risk.
- Default bind is `127.0.0.1` (local host only). Do not expose it publicly. Even LAN exposure can let other devices upload content and consume storage/GPU: use only on a trusted private network, firewall it, and do not port-forward. No authentication is implemented.
- Upload only images and prompts you have rights and permission to use. Generated scenes may visibly differ; chaining frames is an attempt at continuity, **not a promise of identity or seamlessness**.
- Job folders (including uploaded images, prompts and generated video) persist in `data/`; remove them manually when no longer needed. There is no automatic retention/cleanup policy.

## Install and run (Linux recommended)

1. Install NVIDIA drivers and a CUDA-compatible PyTorch build. Use the official selector at <https://pytorch.org/get-started/locally/> and follow its matching command first. The generic `torch` requirement below is not a substitute for matching your CUDA build.
2. Install system `ffmpeg` and verify `nvidia-smi` and `ffmpeg -version` work.
3. From this directory, create a Python 3.10/3.11 environment and install dependencies:

   ```sh
   python -m venv .venv
   . .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Run bound to localhost (first model load/download occurs only when the first job is processed):

   ```sh
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```

   Do not change the host to `0.0.0.0` unless you understand the LAN risk and have protected the host network. There is no API authentication.

Optional environment limits: `CLIPFORGE_DATA_DIR` (job storage path), `CLIPFORGE_MAX_IMAGE_BYTES` (default 20 MiB per image), `CLIPFORGE_MAX_TOTAL_UPLOAD_BYTES` (default 100 MiB per job), and `CLIPFORGE_MAX_DURATION_SECONDS` (default 1800; hard maximum 1800). These are upload/duration safety limits, not performance guarantees. Multiple images have no arbitrary hard-coded image-count setting; total byte limits and duration feasibility apply. Every image is used as a scene-start image, so the requested integer duration must permit at least one second per image (image count <= duration seconds). Thus count is naturally constrained by chosen duration and upload limits; it is not truly unlimited. Duration is divided approximately evenly among images, with leftover seconds allocated to earlier images. Optional per-image prompts override the shared prompt.

## API contract

`POST /jobs` takes multipart form fields:

- `image`: repeat this field for each image, in sequence order; `images` is an alternate repeated field name. Do not send both names in one request.
- `prompt`: required shared prompt string (1–2000 chars).
- `duration_seconds`: required integer, 1 through configured max (default 1800; absolute supported maximum 1800).
- `segment_seconds`: required integer **10**.
- `image_prompts`: optional JSON-encoded string array, exactly one nonempty prompt (up to 2000 chars) per uploaded image. If absent, shared `prompt` applies to all.
- `narration_text`: optional 1–10,000 character PT-BR voiceover. If included, requires `narration_voice`.
- `narration_voice`: `female` or `male`; selects Kokoro `pf_dora` or `pm_alex`. Only meaningful with narration text.
- `lip_sync`: defaults false; true is rejected with HTTP 422 because mouth-animation/lip-sync is not implemented.

Images are JPEG/PNG/WebP, each at most 20 MiB by default, <=40MP, and all images together <=100 MiB by default. One-second minimum per image prevents a job from accepting more scene starts than the requested duration. Supported repeated multipart fields example:

```sh
curl -X POST http://127.0.0.1:8000/jobs \
  -F 'image=@start1.jpg;type=image/jpeg' \
  -F 'image=@start2.png;type=image/png' \
  -F 'prompt=An atmospheric cinematic scene' \
  -F 'image_prompts=["A boat approaches the shore","The boat arrives at sunset"]' \
  -F 'narration_text=Uma narração em português brasileiro.' -F 'narration_voice=female' \
  -F 'duration_seconds=20' -F 'segment_seconds=10'
```

Response: `{ "job_id": "...", "status": "queued" }`.

- `GET /jobs/{job_id}` → `{job_id,status,completed_segments,total_segments,message,video_url}`. `completed_segments` and `total_segments` are logical 10-second segments for Android compatibility; diagnostic model-chunk counters are stored internally; status is `queued`, `running`, `completed`, or `failed`.
- `GET /jobs/{job_id}/video` streams the finished MP4 when completed; otherwise HTTP 409.

A job uses one model-generated scene per image, in upload order. Android progress counts logical 10-second segments (`ceil(duration/10)`); the backend separately tracks model chunks. Each scene is generated sequentially in model-inference chunks no longer than 5 seconds (Wan 2.1 Diffusers documents 81 frames, about 5 seconds at 16 fps), grouped under the requested 10-second segment contract. Consequently a 30-minute request reports 180 logical segments but requires at least 360 model-inference chunks (81 frames each for full 5s chunks, about 29,160 generated frames at 16 fps), plus stitching/encoding; a partial final chunk may adjust the chunk count according to image scene distribution. This is an enormous, likely very slow and expensive-to-run workload, not a practical instant task. There is no time/runtime guarantee. Within a scene, the last generated frame seeds the next chunk as an attempted continuity aid. Different uploaded images intentionally start distinct scenes. The final output is trimmed/stiched locally with ffmpeg at 16 fps and a target of exactly `duration_seconds * 16` frames (subject to decoder/player timebase interpretation). Generation quality, motion, and continuity are not guaranteed.

## Validation

Tests in `tests/` mock model inference, voice synthesis and video processing and validate API/state behavior only. They do **not** validate CUDA, model downloads, real Kokoro TTS inference/audio quality, actual generated video quality, GPU memory, speed, or Android playback. Lip-sync is not supported: narration never claims or attempts to animate a speaker’s mouth. No GPU run is claimed by this project setup.

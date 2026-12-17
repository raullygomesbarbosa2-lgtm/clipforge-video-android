"""API validation tests: no CUDA/model inference is performed."""
from fastapi.testclient import TestClient
from PIL import Image
from io import BytesIO
import main


def png_bytes():
    b = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(b, format="PNG")
    return b.getvalue()


def test_multi_image_contract_and_status(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main.work_queue, "put", lambda job: None)
    client = TestClient(main.app)
    response = client.post("/jobs", data={
        "prompt": "A short cinematic sequence", "duration_seconds": "12",
        "segment_seconds": "10", "image_prompts": '["First scene", "Second scene"]'
    }, files=[("image", ("one.png", png_bytes(), "image/png")),
              ("image", ("two.png", png_bytes(), "image/png"))])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "queued"
    state = client.get(f"/jobs/{body['job_id']}")
    assert state.status_code == 200
    assert set(state.json()) == {"job_id", "status", "completed_segments", "total_segments", "message", "video_url"}
    saved = main.read_state(tmp_path / body["job_id"])
    assert saved["image_prompts"] == ["First scene", "Second scene"]
    # Android reports two logical segments; model performs four <=5s model chunks.
    assert saved["total_segments"] == 2
    assert saved["total_model_chunks"] == 4


def test_1800_seconds_allowed_and_uses_logical_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main.work_queue, "put", lambda job: None)
    client = TestClient(main.app)
    response = client.post("/jobs", data={"prompt": "Long sequence", "duration_seconds": "1800", "segment_seconds": "10"},
                          files=[("image", ("one.png", png_bytes(), "image/png"))])
    assert response.status_code == 200, response.text
    state = main.read_state(tmp_path / response.json()["job_id"])
    assert state["total_segments"] == 180
    assert state["total_model_chunks"] == 360


def test_validation_rejects_bad_segment_or_too_many_images(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    files = [("image", (f"{i}.png", png_bytes(), "image/png")) for i in range(2)]
    res = client.post("/jobs", data={"prompt": "ok", "duration_seconds": "1", "segment_seconds": "10"}, files=files)
    assert res.status_code == 422
    bad = client.post("/jobs", data={"prompt": "ok", "duration_seconds": "2", "segment_seconds": "9"},
                      files=[("image", ("one.png", png_bytes(), "image/png"))])
    assert bad.status_code == 422


def test_narration_fields_saved_for_local_voiceover(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main.work_queue, "put", lambda job: None)
    client = TestClient(main.app)
    response = client.post("/jobs", data={
        "prompt": "A cinematic scene", "duration_seconds": "4", "segment_seconds": "10",
        "narration_text": "Olá, esta é uma narração em português brasileiro.",
        "narration_voice": "female"
    }, files={"image": ("one.png", png_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    saved = main.read_state(tmp_path / response.json()["job_id"])
    assert saved["narration_text"].startswith("Olá")
    assert saved["narration_voice"] == "female"
    assert saved["lip_sync"] is False


def test_narration_rejects_unknown_voice_or_missing_text(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    image = ("one.png", png_bytes(), "image/png")
    common = {"prompt": "A scene", "duration_seconds": "4", "segment_seconds": "10"}
    bad_voice = client.post("/jobs", data={**common, "narration_text": "Olá", "narration_voice": "robot"}, files={"image": image})
    assert bad_voice.status_code == 422
    missing_text = client.post("/jobs", data={**common, "narration_voice": "male"}, files={"image": image})
    assert missing_text.status_code == 422
    too_long = client.post("/jobs", data={**common, "narration_text": "x" * (main.MAX_NARRATION_CHARS + 1), "narration_voice": "male"}, files={"image": image})
    assert too_long.status_code == 422


def test_lip_sync_explicitly_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    response = client.post("/jobs", data={
        "prompt": "A scene", "duration_seconds": "4", "segment_seconds": "10", "lip_sync": "true"
    }, files={"image": ("one.png", png_bytes(), "image/png")})
    assert response.status_code == 422
    assert "not implemented" in response.json()["detail"]


def test_job_runs_voiceover_after_video_and_marks_complete(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "work_queue", type("Q", (), {"put": lambda self, job: None})())
    client = TestClient(main.app)
    created = client.post("/jobs", data={
        "prompt": "A scene", "duration_seconds": "4", "segment_seconds": "10",
        "narration_text": "Olá", "narration_voice": "male"
    }, files={"image": ("one.png", png_bytes(), "image/png")})
    job_id = created.json()["job_id"]
    events = []
    monkeypatch.setattr(main, "make_video", lambda *a, **k: events.append("video"))
    monkeypatch.setattr(main, "render_narration", lambda *a, **k: events.append(("voice", a[1], a[2])))
    main.process_job(job_id)
    state = main.read_state(tmp_path / job_id)
    assert events == ["video", ("voice", "Olá", "male")]
    assert state["status"] == "completed"

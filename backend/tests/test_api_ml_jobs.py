import asyncio
import json
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api, api_ml, audio_renderer, ml_inference


@pytest.fixture
def ml_client(monkeypatch, tmp_path, minimal_midi_path):
    monkeypatch.setattr(api, "TEMP_DIR", tmp_path)
    monkeypatch.setattr(api_ml, "_generation_lock", asyncio.Lock())
    monkeypatch.setattr(api_ml, "_jobs", {})
    monkeypatch.setattr(api_ml, "_job_tasks", set())
    monkeypatch.setattr(api_ml, "get_ml_diagnostics", lambda *args: {"ml_available": True})
    monkeypatch.setattr(api_ml, "get_checkpoint_path", lambda soundfont: None)
    monkeypatch.setattr(api_ml, "decode_audio_prompt", lambda path: ml_inference.DecodedAudioPrompt(
        np.zeros((1, 1), dtype=np.float32), 32000, 1 / 32000
    ))
    monkeypatch.setattr(api_ml, "get_tool_versions", lambda: {})
    monkeypatch.setattr(api_ml, "get_device_diagnostics", lambda device: {
        "selected_device": device, "cuda_available": False,
        "gpu_name": None, "allocated_memory_bytes": None,
    })
    monkeypatch.setattr(api_ml, "get_soundfont_path", lambda style: minimal_midi_path)

    def render(input_path, *args):
        output = input_path.with_suffix(".mp3")
        output.write_bytes(b"mock prompt")
        return output

    monkeypatch.setattr(api_ml, "render_midi_to_audio", render)

    def convert(source, destination):
        destination.write_bytes(b"mock mp3")

    monkeypatch.setattr(audio_renderer, "convert_to_mp3", convert)
    class MidiClient(TestClient):
        def post(self, url, **kwargs):
            if "files" not in kwargs:
                kwargs["files"] = {"file": ("input.mid", minimal_midi_path.read_bytes(), "audio/midi")}
            return super().post(url, **kwargs)

    with MidiClient(api.app) as client:
        yield client


class FakeInference:
    model_name = "mock/model"
    checkpoint_loaded = False

    def load_model(self):
        pass

    def generate_from_text(self, *args, **kwargs):
        pytest.fail("ML requests must never invoke text generation")

    def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
        assert prompt_path.exists()
        if on_decoded:
            on_decoded()
        output_path.write_bytes(b"mock wav")
        return ml_inference.AudioGenerationResult(
            output_path, 45.0, 45.0, "extended", 18.0, "fp16", "none", False
        )


def wait_for_job(client, job_id, statuses=("complete", "failed")):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/remaster_ml/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in statuses:
            return job
        time.sleep(0.01)
    pytest.fail(f"Job {job_id} did not reach {statuses}")


def test_submission_saves_upload_and_job_completes(ml_client, monkeypatch, tmp_path, minimal_midi_path):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    soundfont = tmp_path / "snes.sf2"
    soundfont.touch()
    monkeypatch.setattr(api_ml, "get_soundfont_path", lambda style: soundfont)

    def render(input_path, *args):
        assert input_path.name == "SNESremap_input.mid"
        output = input_path.with_suffix(".mp3")
        output.write_bytes(b"mock prompt")
        return output

    monkeypatch.setattr(api_ml, "render_midi_to_audio", render)
    response = ml_client.post(
        "/api/remaster_ml/jobs",
        files={"file": ("input.mid", minimal_midi_path.read_bytes(), "audio/midi")},
    )
    assert response.status_code == 202
    submitted = response.json()
    assert submitted["job_id"]
    assert submitted["status"] == "queued"
    assert submitted["stage"] == submitted["current_stage"] == "queued"
    assert submitted["current_message"] == submitted["message"] == "Queued for generation"
    assert submitted["created_at"]
    assert submitted["queue_position"] is None
    assert list(tmp_path.glob("*/input.mid"))[0].read_bytes() == minimal_midi_path.read_bytes()
    job = wait_for_job(ml_client, submitted["job_id"])
    assert job["status"] == "complete"
    assert job["stage"] == "complete"
    assert job["progress"] == 100
    assert job["error"] is None
    assert job["result"]["method"] == "musicgen_ml"
    assert job["result"]["prompt_mode"] == "audio"
    metadata = job["result"]["metadata"]
    assert metadata["checkpoint_available"] is False
    assert metadata["checkpoint_path"] is None
    assert metadata["checkpoint_loaded"] is False
    assert metadata["fallback_to_base"] is True
    timings = metadata["timings_seconds"]
    assert set(timings) == {
        "upload_validation", "queue_wait", "generation_lock_wait", "model_loading",
        "baseline_remapping", "midi_prompt_rendering", "conditioning_decode", "musicgen_generation", "audio_encoding", "total_job",
        "mp3_decode_seconds", "conditioning_prepare_seconds", "baseline_remap_seconds",
        "conditioning_render_seconds", "generation_lock_wait_seconds", "model_load_seconds",
        "musicgen_generation_seconds", "audio_encoding_seconds", "total_job_seconds", "realtime_factor",
    }
    assert all(value >= 0 for value in timings.values())
    assert timings["total_job"] >= timings["musicgen_generation"]
    assert job["result"]["generation_lock_wait_seconds"] == timings["generation_lock_wait"]
    assert metadata["generation_lock_wait_seconds"] == timings["generation_lock_wait"]
    assert timings["baseline_remap_seconds"] == timings["baseline_remapping"]
    assert timings["conditioning_render_seconds"] == timings["midi_prompt_rendering"]
    assert timings["mp3_decode_seconds"] == timings["conditioning_decode"]
    assert timings["model_load_seconds"] == timings["model_loading"]
    assert timings["musicgen_generation_seconds"] == timings["musicgen_generation"]
    assert timings["audio_encoding_seconds"] == timings["audio_encoding"]
    assert timings["total_job_seconds"] == timings["total_job"]
    assert timings["realtime_factor"] == timings["musicgen_generation_seconds"] / 45.0
    assert job["result"]["execution_device"] == metadata["execution_device"] == "cpu"
    assert metadata["requested_autocast_dtype"] == "fp16"
    assert metadata["actual_autocast_dtype"] == "none"
    assert metadata["autocast_fallback_used"] is False
    assert any(
        event["message"].startswith("Generation lock acquired after ")
        for event in job["result"]["logs"]
    )
    assert metadata["gpu_diagnostics"]["selected_device"] == "cpu"
    assert metadata["gpu_diagnostics"]["allocated_memory_before_bytes"] is None
    metadata_file = tmp_path / job["result"]["request_id"] / "metadata.json"
    assert json.loads(metadata_file.read_text())["timings_seconds"] == timings


def test_unknown_job_returns_404(ml_client):
    response = ml_client.get("/api/remaster_ml/jobs/missing")
    assert response.status_code == 404
    assert response.json()["code"] == "JOB_NOT_FOUND"


@pytest.mark.parametrize("endpoint", ["/api/remaster_ml", "/api/remaster_ml/jobs"])
def test_ml_requires_midi_file(ml_client, endpoint):
    response = ml_client.post(endpoint, files={})
    assert response.status_code == 400
    assert response.json()["code"] == "MISSING_INPUT"


def test_ml_result_reports_full_length_generation(ml_client, monkeypatch):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    response = ml_client.post("/api/remaster_ml")
    assert response.status_code == 200
    result = response.json()
    for data in (result, result["metadata"]):
        assert data["conditioning_duration_seconds"] == 45.0
        assert data["generated_duration_seconds"] == 45.0
        assert data["generation_strategy"] == "extended"
        assert data["extend_stride"] == 18.0


@pytest.mark.parametrize("loaded", [False, True])
def test_generation_metadata_reports_checkpoint_and_actual_fallback(ml_client, monkeypatch, tmp_path, loaded):
    checkpoint = tmp_path / "best_model_nds.pt"
    checkpoint.touch()
    monkeypatch.setattr(api_ml, "get_checkpoint_path", lambda soundfont: checkpoint)
    inference = FakeInference()
    inference.checkpoint_loaded = loaded
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: inference)

    response = ml_client.post("/api/remaster_ml", data={"soundfont": "nds"})
    assert response.status_code == 200
    metadata = response.json()["metadata"]
    assert metadata["checkpoint_available"] is True
    assert metadata["checkpoint_path"] == str(checkpoint)
    assert metadata["checkpoint_loaded"] is loaded
    assert metadata["fallback_to_base"] is not loaded


@pytest.mark.parametrize("endpoint", ["/api/remaster_ml", "/api/remaster_ml/jobs"])
def test_incompatible_checkpoint_returns_structured_error(ml_client, monkeypatch, endpoint):
    class IncompatibleInference(FakeInference):
        def load_model(self):
            raise ml_inference.CheckpointIncompatibleError(
                "The checkpoint was trained for a different MusicGen architecture. "
                "The current runtime model is facebook/musicgen-melody. "
                "The checkpoint must be retrained from the same Melody architecture."
            )

    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: IncompatibleInference())
    response = ml_client.post(endpoint)
    if endpoint.endswith("/jobs"):
        job = wait_for_job(ml_client, response.json()["job_id"])
        assert job["status"] == "failed"
        error = job["error"]
    else:
        assert response.status_code == 422
        error = response.json()
    assert error["code"] == "CHECKPOINT_INCOMPATIBLE"
    assert "facebook/musicgen-melody" in error["detail"]
    assert "retrained" in error["detail"]


def test_fallback_warning_is_recorded_in_result(ml_client, monkeypatch, tmp_path):
    checkpoint = tmp_path / "best_model_nds.pt"
    checkpoint.touch()
    monkeypatch.setattr(api_ml, "get_checkpoint_path", lambda soundfont: checkpoint)
    inference = FakeInference()
    inference.checkpoint_warning = "Incompatible checkpoint. Fine-tuned checkpoint was not used."
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: inference)
    response = ml_client.post("/api/remaster_ml", data={"soundfont": "nds"})
    assert response.status_code == 200
    result = response.json()
    assert result["metadata"]["checkpoint_loaded"] is False
    assert result["metadata"]["fallback_to_base"] is True
    assert result["metadata"]["checkpoint_warning"] == inference.checkpoint_warning
    assert any(log["level"] == "warn" and log["message"] == inference.checkpoint_warning for log in result["logs"])


def test_autocast_fallback_is_recorded_in_result_provenance_and_logs(ml_client, monkeypatch):
    class AutocastFallbackInference(FakeInference):
        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            if on_decoded:
                on_decoded()
            output_path.write_bytes(b"mock wav")
            return ml_inference.AudioGenerationResult(
                output_path, 45.0, 45.0, "extended", 18.0, "bf16", "fp16", True
            )

    monkeypatch.setattr(
        api_ml, "get_inference_engine", lambda *args, **kwargs: AutocastFallbackInference()
    )
    result = ml_client.post("/api/remaster_ml").json()

    assert result["requested_autocast_dtype"] == "bf16"
    assert result["actual_autocast_dtype"] == "fp16"
    assert result["autocast_fallback_used"] is True
    assert result["metadata"]["actual_autocast_dtype"] == "fp16"
    assert any(
        event["level"] == "warn" and "retried once using FP16 autocast" in event["message"]
        for event in result["logs"]
    )


def test_ml_health_accepts_soundfont(ml_client, monkeypatch):
    monkeypatch.setattr(api_ml, "get_ml_diagnostics", lambda soundfont="snes": {
        "ml_available": True, "soundfont": soundfont,
        "checkpoint_available": False, "checkpoint_path": None,
        "checkpoint_loaded": False, "fallback_to_base": True,
    })
    response = ml_client.get("/api/ml/health?soundfont=nds")
    assert response.status_code == 200
    assert response.json()["details"]["soundfont"] == "nds"
    assert ml_client.get("/api/ml/health?soundfont=invalid").status_code == 400


@pytest.mark.parametrize("endpoint", ["/api/remaster_ml", "/api/remaster_ml/jobs"])
def test_removed_soundfont_rejected_in_ml_requests(ml_client, monkeypatch, endpoint):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    response = ml_client.post(endpoint, data={"soundfont": "PS2"})
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_SOUNDFONT"
    assert "ps2" in response.json()["detail"].lower()


def test_removed_soundfont_rejected_in_ml_health(ml_client):
    response = ml_client.get("/api/ml/health?soundfont=ps2")
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_SOUNDFONT"


@pytest.mark.parametrize("soundfont", ["snes", "gba", "nds", "wii"])
def test_supported_soundfonts_remain_available_for_ml(ml_client, monkeypatch, soundfont):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    response = ml_client.post("/api/remaster_ml", data={"soundfont": soundfont})
    assert response.status_code == 200
    assert response.json()["prompt_soundfont"] == soundfont


def test_ml_available_styles_excludes_removed_soundfont(monkeypatch):
    monkeypatch.setattr(api_ml, "check_ml_dependencies", lambda: {"audiocraft": True})
    assert api_ml.get_ml_available_styles() == ["snes", "gba", "nds", "wii"]


def test_failed_job_retains_error_and_cleans_workspace(ml_client, monkeypatch, tmp_path):
    class FailingInference(FakeInference):
        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            raise RuntimeError("mock generation failed")

    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FailingInference())
    response = ml_client.post("/api/remaster_ml/jobs")
    job = wait_for_job(ml_client, response.json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"]["code"] == "PROCESSING_ERROR"
    assert "mock generation failed" in job["error"]["debug"]
    assert not list(tmp_path.iterdir())


def test_jobs_serialize_model_generation(ml_client, monkeypatch, minimal_midi_path):
    first_entered = threading.Event()
    release_first = threading.Event()
    second_loading = threading.Event()
    release_second_loading = threading.Event()
    second_entered = threading.Event()
    calls = []

    class BlockingInference(FakeInference):
        def __init__(self, is_second=False):
            self.is_second = is_second

        def load_model(self):
            if self.is_second:
                second_loading.set()
                assert release_second_loading.wait(5)

        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            calls.append(prompt_path.stem.rsplit("_", 1)[-1])
            if prompt_path.stem.endswith("_first"):
                first_entered.set()
                assert release_first.wait(5)
            else:
                second_entered.set()
            return super().generate_from_audio(prompt_path, output_path, on_decoded)

    inference_count = [0]

    def create_inference(*args, **kwargs):
        inference_count[0] += 1
        return BlockingInference(is_second=inference_count[0] == 2)

    monkeypatch.setattr(api_ml, "get_inference_engine", create_inference)
    first = ml_client.post("/api/remaster_ml/jobs", files={"file": ("first.mid", minimal_midi_path.read_bytes(), "audio/midi")}).json()["job_id"]
    second = None
    try:
        assert first_entered.wait(5)
        second = ml_client.post("/api/remaster_ml/jobs", files={"file": ("second.mid", minimal_midi_path.read_bytes(), "audio/midi")}).json()["job_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            waiting = ml_client.get(f"/api/remaster_ml/jobs/{second}").json()
            if waiting["stage"] == "waiting_for_generation_lock":
                break
            time.sleep(0.01)
        assert waiting["stage"] == "waiting_for_generation_lock"
        assert waiting["current_stage"] == "waiting_for_generation_lock"
        assert waiting["queue_position"] == 2
        assert waiting["active_generation_job_id"] == first
        assert waiting["generation_lock_wait_seconds"] > 0
        assert waiting["created_at"]
        assert first in waiting["current_message"]
        assert not second_entered.is_set()
        release_first.set()
        assert wait_for_job(ml_client, first)["status"] == "complete"
        assert second_loading.wait(5)
        active = ml_client.get(f"/api/remaster_ml/jobs/{second}").json()
        assert active["stage"] == "loading_model"
        assert active["progress"] == 30
        assert active["queue_position"] is None
    finally:
        release_first.set()
        release_second_loading.set()
    assert second is not None
    assert wait_for_job(ml_client, first)["status"] == "complete"
    assert wait_for_job(ml_client, second)["status"] == "complete"
    assert calls == ["first", "second"]


def test_mp3_decode_is_once_per_job_and_outside_generation_lock(ml_client, monkeypatch, minimal_midi_path):
    first_entered = threading.Event()
    release_first = threading.Event()
    second_decode_finished = threading.Event()
    second_entered = threading.Event()
    decoded_paths = []

    def decode_prompt(path):
        decoded_paths.append(path.name)
        if path.stem.endswith("_second"):
            second_decode_finished.set()
        return ml_inference.DecodedAudioPrompt(np.zeros((1, 1), dtype=np.float32), 32000, 1 / 32000)

    class BlockingInference(FakeInference):
        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            if prompt_path.stem.endswith("_first"):
                first_entered.set()
                assert release_first.wait(5)
            else:
                second_entered.set()
            return super().generate_from_audio(prompt_path, output_path, on_decoded, decoded_prompt)

    monkeypatch.setattr(api_ml, "decode_audio_prompt", decode_prompt)
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: BlockingInference())
    first = ml_client.post(
        "/api/remaster_ml/jobs",
        files={"file": ("first.mid", minimal_midi_path.read_bytes(), "audio/midi")},
    ).json()["job_id"]
    try:
        assert first_entered.wait(5)
        second = ml_client.post(
            "/api/remaster_ml/jobs",
            files={"file": ("second.mid", minimal_midi_path.read_bytes(), "audio/midi")},
        ).json()["job_id"]
        assert second_decode_finished.wait(5)
        waiting = ml_client.get(f"/api/remaster_ml/jobs/{second}").json()
        assert waiting["stage"] == "waiting_for_generation_lock"
        assert waiting["active_generation_job_id"] == first
        assert not second_entered.is_set()
        assert decoded_paths.count("SNESremap_first.mp3") == 1
        assert decoded_paths.count("SNESremap_second.mp3") == 1
    finally:
        release_first.set()
    assert wait_for_job(ml_client, first)["status"] == "complete"
    assert wait_for_job(ml_client, second)["status"] == "complete"


def test_synchronous_endpoint_still_returns_result(ml_client, monkeypatch):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    response = ml_client.post("/api/remaster_ml")
    assert response.status_code == 200
    assert response.json()["method"] == "musicgen_ml"
    assert response.json()["metadata"]["timings_seconds"]["total_job"] >= 0


@pytest.mark.parametrize("endpoint", ["/api/remaster_ml", "/api/remaster_ml/jobs"])
def test_remapped_mp3_is_musicgen_conditioning(ml_client, monkeypatch, endpoint):
    calls = []
    actual_remap = api_ml.remap_midi

    def remap(midi, soundfont_id):
        calls.append(("remap", soundfont_id))
        return actual_remap(midi, soundfont_id=soundfont_id)

    def render(midi_path, soundfont_path, *args):
        calls.append(("render", midi_path.name))
        assert midi_path.name == "NDSremap_input.mid"
        audio = midi_path.with_suffix(".mp3")
        audio.write_bytes(b"remapped mp3")
        return audio

    class VerifyInference(FakeInference):
        model_name = "facebook/musicgen-melody"

        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            calls.append(("generate", prompt_path.name))
            assert prompt_path.read_bytes() == b"remapped mp3"
            return super().generate_from_audio(prompt_path, output_path, on_decoded)

    monkeypatch.setattr(api_ml, "remap_midi", remap)
    original_soundfont = api_ml.get_soundfont_path
    def get_selected_soundfont(style):
        assert style == "nds"
        return original_soundfont(style)
    monkeypatch.setattr(api_ml, "get_soundfont_path", get_selected_soundfont)
    monkeypatch.setattr(api_ml, "render_midi_to_audio", render)
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: VerifyInference())
    response = ml_client.post(endpoint, data={"soundfont": "nds"})
    assert response.status_code in (200, 202)
    result = response.json()
    if endpoint.endswith("/jobs"):
        job = wait_for_job(ml_client, result["job_id"])
        assert job["status"] == "complete", job
        result = job["result"]
    assert calls == [("remap", "nds"), ("render", "NDSremap_input.mid"), ("generate", "NDSremap_input.mp3")]
    assert result["conditioning_source"] == result["metadata"]["conditioning_source"] == "baseline_remapped_mp3"
    assert result["selected_soundfont"] == "nds"
    assert result["conditioning_midi"] == "NDSremap_input.mid"
    assert result["conditioning_audio"] == "NDSremap_input.mp3"
    assert result["model_name"] == "facebook/musicgen-melody"
    assert ml_client.get(result["conditioning_midi_url"]).status_code == 200
    assert ml_client.get(result["conditioning_audio_url"]).content == b"remapped mp3"
    messages = [event["message"] for event in result["logs"]]
    lock_wait_log = next(
        message for message in messages
        if message.startswith("Generation lock acquired after ") and message.endswith(" seconds")
    )
    decode_log = next(
        message for message in messages
        if message.startswith("Remapped MP3 decoded in ") and message.endswith(" seconds")
    )
    ordered_events = [
        "MIDI remapped to SoundFont",
        "Remapped MIDI rendered to WAV",
        "Remapped MP3 created",
        decode_log,
        lock_wait_log,
        "MusicGen Melody generation started",
        "MusicGen audio generated",
        "Final ML MP3 created",
    ]
    assert [messages.index(event) for event in ordered_events] == sorted(
        messages.index(event) for event in ordered_events
    )


def test_conditioning_downloads_support_non_ascii_input_names(ml_client, monkeypatch, minimal_midi_path):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: FakeInference())
    response = ml_client.post(
        "/api/remaster_ml",
        files={"file": ("melodie-é.mid", minimal_midi_path.read_bytes(), "audio/midi")},
    )
    assert response.status_code == 200
    assert ml_client.get(response.json()["conditioning_midi_url"]).status_code == 200
    assert ml_client.get(response.json()["conditioning_audio_url"]).status_code == 200
    assert ml_client.get(response.json()["audio_url"]).status_code == 200


@pytest.mark.parametrize("failed_step", ["remap", "render"])
def test_conditioning_failure_does_not_start_musicgen(ml_client, monkeypatch, failed_step):
    def fail(*args, **kwargs):
        raise RuntimeError(f"{failed_step} failed")

    monkeypatch.setattr(api_ml, "remap_midi" if failed_step == "remap" else "render_midi_to_audio", fail)
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: pytest.fail("Model must not start"))
    response = ml_client.post("/api/remaster_ml")
    assert response.status_code == 500
    assert f"{failed_step} failed" in response.json()["debug"]


def test_invalid_midi_rejected_before_musicgen(ml_client, monkeypatch):
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: pytest.fail("Model must not start"))
    response = ml_client.post("/api/remaster_ml", files={"file": ("broken.mid", b"bad", "audio/midi")})
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_MIDI"


def test_decode_failure_returns_explicit_error(ml_client, monkeypatch):
    class DecodeFailure(FakeInference):
        def generate_from_audio(self, *args, **kwargs):
            raise audio_renderer.ConditioningDecodeError("decoder failed")

    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: DecodeFailure())
    response = ml_client.post("/api/remaster_ml")
    assert response.status_code == 500
    assert response.json()["code"] == "CONDITIONING_DECODE_FAILED"
    assert "decoder failed" in response.json()["debug"]


def test_unavailable_ml_preserves_error_code(ml_client, monkeypatch):
    monkeypatch.setattr(api_ml, "get_ml_diagnostics", lambda *args: {
        "ml_available": False, "ml_reason": "Unavailable", "recommended_action": "Install dependencies"
    })
    for endpoint in ("/api/remaster_ml", "/api/remaster_ml/jobs"):
        response = ml_client.post(endpoint)
        assert response.status_code == 503
        assert response.json()["code"] == "ML_UNAVAILABLE"


def test_repeated_jobs_reuse_engine_and_isolate_checkpoints(ml_client, monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for style in ("snes", "gba"):
        (checkpoint_dir / f"best_model_{style}.pt").touch()
    created = []

    class CachedInference(FakeInference):
        def __init__(self, soundfont, conditioning):
            self.soundfont_id = soundfont
            self.conditioning_type = conditioning
            self.loaded = False
            self.load_count = 0
            created.append(self)

        def load_model(self):
            if not self.loaded:
                self.load_count += 1
                self.loaded = True

    monkeypatch.setattr(ml_inference, "_inference_instances", {})
    monkeypatch.setattr(ml_inference, "MusicGenInference", CachedInference)
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {"model_name": "mock"})
    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda style: checkpoint_dir / f"best_model_{style}.pt")
    for style in ("snes", "gba", "snes"):
        response = ml_client.post("/api/remaster_ml/jobs", data={"soundfont": style})
        assert wait_for_job(ml_client, response.json()["job_id"])["status"] == "complete"
    assert [engine.soundfont_id for engine in created] == ["snes", "gba"]
    assert [engine.load_count for engine in created] == [1, 1]


def test_failed_generation_releases_lock_and_cuda_cache(ml_client, monkeypatch, tmp_path):
    released = []

    class FailsOnce(FakeInference):
        device = "cuda:0"
        calls = 0

        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            self.calls += 1
            if self.calls == 1:
                output_path.write_bytes(b"partial")
                raise RuntimeError("CUDA out of memory")
            return super().generate_from_audio(prompt_path, output_path, on_decoded)

    inference = FailsOnce()
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: inference)
    monkeypatch.setattr(api_ml, "release_cuda_cache", lambda device: released.append(device))
    first = ml_client.post("/api/remaster_ml/jobs").json()["job_id"]
    failed = wait_for_job(ml_client, first)
    assert failed["status"] == "failed"
    assert "CUDA out of memory" in failed["error"]["debug"]
    assert not list(tmp_path.iterdir())
    second = ml_client.post("/api/remaster_ml/jobs").json()["job_id"]
    assert wait_for_job(ml_client, second)["status"] == "complete"
    assert released == ["cuda:0"]


def test_model_loading_does_not_block_job_polling(ml_client, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    class SlowLoad(FakeInference):
        def load_model(self):
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: SlowLoad())
    job_id = ml_client.post("/api/remaster_ml/jobs").json()["job_id"]
    try:
        assert entered.wait(5)
        response = ml_client.get(f"/api/remaster_ml/jobs/{job_id}")
        assert response.status_code == 200
        assert response.json()["stage"] == "loading_model"
    finally:
        release.set()
    assert wait_for_job(ml_client, job_id)["status"] == "complete"


def test_cleanup_preserves_active_long_running_job(ml_client, monkeypatch, tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class BlockingInference(FakeInference):
        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            entered.set()
            assert release.wait(5)
            return super().generate_from_audio(prompt_path, output_path, on_decoded)

    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: BlockingInference())
    job_id = ml_client.post("/api/remaster_ml/jobs").json()["job_id"]
    try:
        assert entered.wait(5)
        workspace = next(tmp_path.iterdir())
        old_time = time.time() - 7200
        os.utime(workspace, (old_time, old_time))
        stale = tmp_path / "old_workspace"
        stale.mkdir()
        os.utime(stale, (old_time, old_time))
        with pytest.raises(asyncio.TimeoutError):
            asyncio.run(asyncio.wait_for(api.cleanup_old_files(), timeout=0.1))
        assert workspace.is_dir()
        assert not stale.exists()
    finally:
        release.set()
    assert wait_for_job(ml_client, job_id)["status"] == "complete"
    assert workspace not in api._active_ml_workspaces


def test_cuda_memory_samples_are_in_result_metadata(ml_client, monkeypatch):
    class GpuInference(FakeInference):
        device = "cuda:0"

    samples = iter((128, 256))
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: GpuInference())
    monkeypatch.setattr(api_ml, "get_device_diagnostics", lambda device: {
        "selected_device": device, "cuda_available": True,
        "gpu_name": "Mock GPU", "allocated_memory_bytes": next(samples),
    })
    job_id = ml_client.post("/api/remaster_ml/jobs").json()["job_id"]
    job = wait_for_job(ml_client, job_id)
    assert job["status"] == "complete"
    assert job["result"]["metadata"]["gpu_diagnostics"] == {
        "selected_device": "cuda:0", "cuda_available": True, "gpu_name": "Mock GPU",
        "allocated_memory_before_bytes": 128, "allocated_memory_after_bytes": 256,
    }


@pytest.mark.parametrize("blocked_stage", ["remapping", "rendering_conditioning", "conditioning", "generating", "encoding"])
def test_expensive_worker_stages_do_not_block_polling(ml_client, monkeypatch, tmp_path, minimal_midi_path, blocked_stage):
    entered = threading.Event()
    release = threading.Event()

    def block(stage):
        if stage == blocked_stage:
            entered.set()
            assert release.wait(5)

    class BlockingInference(FakeInference):
        def generate_from_audio(self, prompt_path, output_path, on_decoded=None, decoded_prompt=None):
            block("conditioning")
            if on_decoded:
                on_decoded()
            block("generating")
            return super().generate_from_audio(prompt_path, output_path)

    original_remap = api_ml.remap_midi

    def remap(*args, **kwargs):
        block("remapping")
        return original_remap(*args, **kwargs)

    def render(input_path, *args):
        block("rendering_conditioning")
        output = input_path.with_suffix(".mp3")
        output.write_bytes(b"mock prompt")
        return output

    def convert(source, destination):
        block("encoding")
        destination.write_bytes(b"mock mp3")

    soundfont = tmp_path / "snes.sf2"
    soundfont.touch()
    monkeypatch.setattr(api_ml, "get_soundfont_path", lambda style: soundfont)
    monkeypatch.setattr(api_ml, "remap_midi", remap)
    monkeypatch.setattr(api_ml, "get_inference_engine", lambda *args, **kwargs: BlockingInference())
    monkeypatch.setattr(api_ml, "render_midi_to_audio", render)
    monkeypatch.setattr(audio_renderer, "convert_to_mp3", convert)
    response = ml_client.post(
        "/api/remaster_ml/jobs",
        files={"file": ("input.mid", minimal_midi_path.read_bytes(), "audio/midi")},
    )
    job_id = response.json()["job_id"]
    try:
        assert entered.wait(5)
        assert ml_client.get(f"/api/remaster_ml/jobs/{job_id}").json()["stage"] == blocked_stage
    finally:
        release.set()
    assert wait_for_job(ml_client, job_id)["status"] == "complete"
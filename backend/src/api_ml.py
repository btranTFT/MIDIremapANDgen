"""ML-based audio generation endpoint using MusicGen."""

import asyncio
import json
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

import mido
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.audio_renderer import ConditioningDecodeError, get_tool_versions, render_midi_to_audio
from src.instrument_mapper import get_channel_classifications, remap_midi
from src.log_events import log_event
from src.ml_inference import (
    CheckpointIncompatibleError,
    check_ml_dependencies,
    get_checkpoint_path,
    get_device_diagnostics,
    get_inference_engine,
    get_ml_diagnostics,
    decode_audio_prompt,
    release_cuda_cache,
)
from src.schema import (
    error_body,
    is_allowed_content_type,
    is_allowed_extension,
    MAX_UPLOAD_BYTES,
    safe_midi_input_basename,
    validate_soundfont_id,
)
from src.soundfonts import get_soundfont_path, list_soundfonts

router = APIRouter()
_generation_lock = asyncio.Lock()
_generation_lock_active = False
_generation_lock_active_job_id: str | None = None
_jobs: dict[str, dict] = {}
_job_tasks: set[asyncio.Task] = set()


def _set_stage(job: dict | None, stage: str, progress: int, message: str):
    if job is not None:
        job.update(
            stage=stage,
            current_stage=stage,
            progress=progress,
            message=message,
            current_message=message,
        )


def _queue_position(job_id: str) -> int | None:
    waiting_jobs = sorted(
        (job for job in _jobs.values() if job.get("stage") == "waiting_for_generation_lock"),
        key=lambda job: job.get("_generation_lock_wait_started", float("inf")),
    )
    waiting_index = next(
        (index for index, job in enumerate(waiting_jobs) if job.get("job_id") == job_id),
        None,
    )
    if waiting_index is None:
        return None
    return waiting_index + 1 + int(_generation_lock_active)


@asynccontextmanager
async def _generation_slot(job: dict | None):
    global _generation_lock_active, _generation_lock_active_job_id

    lock_started = time.perf_counter()
    if job is not None:
        job["_generation_lock_wait_started"] = lock_started
        job["generation_lock_wait_seconds"] = 0.0
        _set_stage(job, "waiting_for_generation_lock", 25, "Waiting for another ML job")

    async with _generation_lock:
        waited = time.perf_counter() - lock_started
        if job is not None:
            job["generation_lock_wait_seconds"] = waited
            job.pop("_generation_lock_wait_started", None)
        _generation_lock_active = True
        _generation_lock_active_job_id = job.get("job_id") if job is not None else None
        try:
            yield waited
        finally:
            _generation_lock_active = False
            _generation_lock_active_job_id = None


def _job_response(job: dict) -> dict:
    response = {key: value for key, value in job.items() if not key.startswith("_")}
    response["current_stage"] = response.get("stage")
    response["current_message"] = response.get("message")
    response.setdefault("generation_lock_wait_seconds", 0.0)
    response["queue_position"] = None
    response["active_generation_job_id"] = None
    if job.get("stage") == "waiting_for_generation_lock":
        started = job.get("_generation_lock_wait_started")
        if started is not None:
            response["generation_lock_wait_seconds"] = max(0.0, time.perf_counter() - started)
        response["queue_position"] = _queue_position(job["job_id"])
        response["active_generation_job_id"] = _generation_lock_active_job_id
        position = response["queue_position"]
        message = "Waiting for another ML job"
        if position is not None:
            message += f" (queue position {position})"
        active_job_id = response["active_generation_job_id"]
        if active_job_id:
            message += f"; active job {active_job_id}"
        response["message"] = message
        response["current_message"] = message
    return response


@dataclass
class ConditioningArtifacts:
    midi_path: Path
    audio_path: Path
    soundfont: str
    classifications: dict
    logs: list


async def _prepare_conditioning(input_path: Path, soundfont: str, job: dict | None, timings: dict) -> ConditioningArtifacts:
    logs = []
    soundfont_path = get_soundfont_path(soundfont)
    if not soundfont_path.is_file():
        raise HTTPException(503, detail=error_body(f"Soundfont not found: {soundfont_path.name}", code="SOUNDFONT_NOT_FOUND"))
    _set_stage(job, "remapping", 10, "Remapping MIDI to SoundFont")
    started = time.perf_counter()
    try:
        midi = await asyncio.to_thread(mido.MidiFile, str(input_path))
    except (OSError, EOFError, ValueError) as exc:
        raise HTTPException(400, detail=error_body("Invalid MIDI file.", code="INVALID_MIDI", debug=str(exc))) from exc
    classifications = await asyncio.to_thread(get_channel_classifications, midi, soundfont_id=soundfont)
    remapped = await asyncio.to_thread(remap_midi, midi, soundfont_id=soundfont)
    safe_stem = "".join(c for c in input_path.stem if c.isascii() and (c.isalnum() or c in "-_"))[:200] or "song"
    midi_path = input_path.parent / f"{soundfont.upper()}remap_{safe_stem}.mid"
    await asyncio.to_thread(remapped.save, str(midi_path))
    timings["baseline_remapping"] = time.perf_counter() - started
    logs.append(log_event("info", "remap", "MIDI remapped to SoundFont"))

    _set_stage(job, "rendering_conditioning", 20, "Rendering remapped audio")
    started = time.perf_counter()
    audio_path = await asyncio.to_thread(render_midi_to_audio, midi_path, soundfont_path, "mp3", False, 0.35)
    if not audio_path.is_file():
        raise RuntimeError("Baseline remapped MP3 was not created.")
    timings["midi_prompt_rendering"] = time.perf_counter() - started
    logs.append(log_event("info", "render", "Remapped MIDI rendered to WAV"))
    logs.append(log_event("info", "encode", "Remapped MP3 created"))
    return ConditioningArtifacts(midi_path, audio_path, soundfont, classifications, logs)


def _safe_midi_duration_seconds(midi_path: Path, fallback_seconds: float = 8.0) -> float:
    """Return MIDI duration in seconds, falling back to a sane default on parse issues."""
    try:
        midi = mido.MidiFile(str(midi_path))
        duration = float(getattr(midi, "length", 0.0) or 0.0)
        if duration > 0.0:
            return duration
    except Exception:
        pass
    return fallback_seconds


def get_ml_availability() -> bool:
    """Return True when AudioCraft is installed; checkpoints are optional."""
    diagnostics = get_ml_diagnostics()
    return bool(diagnostics["ml_available"])


def get_ml_available_styles() -> list:
    """Return styles available to ML, including base-model styles."""
    deps = check_ml_dependencies()
    if not deps.get("audiocraft"):
        return []
    return [soundfont["id"] for soundfont in list_soundfonts()]


@router.get("/ml/health")
async def ml_health(soundfont: str = "snes"):
    """Check ML dependencies and optional style checkpoints."""
    diagnostics = get_ml_diagnostics(validate_soundfont_id(soundfont))
    status = "ready" if get_ml_availability() else "unavailable"
    return {"status": status, "details": diagnostics}


@router.get("/ml/available_soundfonts")
async def ml_available_soundfonts():
    """Get list of soundfonts with available ML models."""
    deps = check_ml_dependencies()
    return {
        "available": deps.get("available_soundfonts", []),
        "audiocraft_installed": deps.get("audiocraft", False),
    }


async def _prepare_ml_request(file, soundfont):
    from src.api import _active_ml_workspaces, create_workspace
    
    # Validate soundfont
    soundfont = validate_soundfont_id(soundfont)

    if file is None:
        raise HTTPException(400, detail=error_body("A MIDI file is required for ML generation.", code="MISSING_INPUT"))

    # Validate ML dependencies for this specific soundfont
    diagnostics = await asyncio.to_thread(get_ml_diagnostics, soundfont)
    if not diagnostics["ml_available"]:
        raise HTTPException(
            503,
            detail=error_body(
                diagnostics["ml_reason"],
                code="ML_UNAVAILABLE",
                debug=diagnostics["recommended_action"],
            ),
        )
    if not is_allowed_extension(file.filename or ""):
        raise HTTPException(
            400,
            detail=error_body(
                "Only .mid, .midi files accepted for ML generation",
                code="INVALID_EXTENSION",
            ),
        )
    if not is_allowed_content_type(file.content_type):
        raise HTTPException(
            415,
            detail=error_body(
                "Content-Type not allowed for upload. Use audio/midi or application/octet-stream.",
                code="INVALID_CONTENT_TYPE",
            ),
        )

    workspace = create_workspace()
    _active_ml_workspaces.add(workspace)
    input_basename = safe_midi_input_basename(file.filename or "input.mid")
    input_path = workspace / input_basename

    try:
        read_size = 0
        chunk_size = 1024 * 1024
        with input_path.open("wb") as output_file:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                read_size += len(chunk)
                if read_size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413,
                        detail=error_body(
                            f"File exceeds maximum size ({MAX_UPLOAD_BYTES // (1024*1024)} MiB).",
                            code="PAYLOAD_TOO_LARGE",
                        ),
                    )
                output_file.write(chunk)
        return workspace, input_basename, soundfont
    except HTTPException:
        _active_ml_workspaces.discard(workspace)
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    except asyncio.CancelledError:
        _active_ml_workspaces.discard(workspace)
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    except Exception as exc:
        _active_ml_workspaces.discard(workspace)
        shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(
            500,
            detail=error_body("ML generation failed. Check logs or try again.", code="PROCESSING_ERROR", debug=str(exc)),
        )


async def _generate_ml(workspace, input_basename, soundfont, started_at, prepared_at, job=None):
    from src.api import _active_ml_workspaces, _schedule_cleanup

    input_path = workspace / input_basename
    try:
        timings = {
            "upload_validation": prepared_at - started_at,
            "queue_wait": time.perf_counter() - prepared_at,
            "model_loading": 0.0,
            "baseline_remapping": 0.0,
            "midi_prompt_rendering": 0.0,
            "conditioning_decode": 0.0,
            "musicgen_generation": 0.0,
            "audio_encoding": 0.0,
            "mp3_decode_seconds": 0.0,
        }
        processing_logs = [
            log_event(
                "info",
                "upload",
                "MIDI file received and saved",
            )
        ]
        stem = Path(input_basename).stem
        safe_stem = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in stem).strip("_")[:200] or "song"
        output_filename = f"ML_{soundfont.upper()}_{safe_stem}.wav"
        output_wav_path = workspace / output_filename

        conditioning = await _prepare_conditioning(input_path, soundfont, job, timings)
        processing_logs.extend(conditioning.logs)

        _set_stage(job, "decoding_conditioning", 22, "Decoding remapped MP3")
        decode_started = time.perf_counter()
        decoded_prompt = await asyncio.to_thread(decode_audio_prompt, conditioning.audio_path)
        timings["mp3_decode_seconds"] = time.perf_counter() - decode_started
        timings["conditioning_decode"] = timings["mp3_decode_seconds"]
        processing_logs.append(log_event(
            "info",
            "conditioning",
            f"Remapped MP3 decoded in {timings['mp3_decode_seconds']:.2f} seconds",
        ))

        async with _generation_slot(job) as lock_wait:
            timings["generation_lock_wait"] = lock_wait
            if job is not None:
                _set_stage(job, "loading_model", 30, "Loading MusicGen Melody")
            processing_logs.append(log_event(
                "info",
                "queue",
                f"Generation lock acquired after {lock_wait:.2f} seconds",
            ))
            stage_started = time.perf_counter()
            inference = await asyncio.to_thread(get_inference_engine, soundfont, conditioning_type="audio")
            await asyncio.to_thread(inference.load_model)
            checkpoint_warning = getattr(inference, "checkpoint_warning", None)
            if checkpoint_warning:
                processing_logs.append(log_event("warn", "checkpoint", checkpoint_warning))
            timings["model_loading"] = time.perf_counter() - stage_started
            device = str(getattr(inference, "device", "cpu"))
            actual_device = str(getattr(inference, "actual_device", None) or device)
            gpu_before = await asyncio.to_thread(get_device_diagnostics, device)
            _set_stage(job, "conditioning", 40, "Preparing remapped audio for MusicGen")
            stage_started = time.perf_counter()
            loop = asyncio.get_running_loop()
            decoded_at = [stage_started]

            def on_decoded():
                decoded_at[0] = time.perf_counter()
                def report():
                    _set_stage(job, "generating", 50, "Generating full-length audio")
                    processing_logs.append(log_event("info", "generate", "MusicGen Melody generation started"))
                loop.call_soon_threadsafe(report)

            generation = asyncio.create_task(asyncio.to_thread(
                inference.generate_from_audio,
                conditioning.audio_path,
                output_wav_path,
                on_decoded,
                decoded_prompt,
            ))
            try:
                generated = await asyncio.shield(generation)
            except asyncio.CancelledError:
                try:
                    await generation
                finally:
                    await asyncio.to_thread(release_cuda_cache, device)
                    shutil.rmtree(workspace, ignore_errors=True)
                raise
            except Exception:
                await asyncio.to_thread(release_cuda_cache, device)
                raise
            timings["conditioning_prepare_seconds"] = decoded_at[0] - stage_started
            timings["musicgen_generation"] = time.perf_counter() - decoded_at[0]
            gpu_after = await asyncio.to_thread(get_device_diagnostics, device)
        if generated.autocast_fallback_used:
            processing_logs.append(log_event(
                "warn",
                "autocast",
                "BF16 CUDA kernel failed; generation was retried once using FP16 autocast.",
            ))
        processing_logs.append(log_event("info", "encode", "MusicGen audio generated"))

        _set_stage(job, "encoding", 85, "Encoding generated audio")
        stage_started = time.perf_counter()
        from src.audio_renderer import convert_to_mp3
        output_mp3_path = generated.path.with_suffix(".mp3")
        await asyncio.to_thread(convert_to_mp3, generated.path, output_mp3_path)
        timings["audio_encoding"] = time.perf_counter() - stage_started
        processing_logs.append(log_event("info", "encode", "Final ML MP3 created"))

        checkpoint_path = get_checkpoint_path(soundfont)
        tool_versions = await asyncio.to_thread(get_tool_versions)
        timings["total_job"] = time.perf_counter() - started_at
        timings.update({
            "baseline_remap_seconds": timings["baseline_remapping"],
            "conditioning_render_seconds": timings["midi_prompt_rendering"],
            "generation_lock_wait_seconds": timings["generation_lock_wait"],
            "model_load_seconds": timings["model_loading"],
            "musicgen_generation_seconds": timings["musicgen_generation"],
            "audio_encoding_seconds": timings["audio_encoding"],
            "total_job_seconds": timings["total_job"],
            "realtime_factor": timings["musicgen_generation"] / max(generated.generated_duration_seconds, 1e-9),
        })
        provenance = {
            "input_filename": input_basename,
            "mode": "ml",
            "style": soundfont,
            "conditioning_source": "baseline_remapped_mp3",
            "conditioning_midi": conditioning.midi_path.name,
            "conditioning_audio": conditioning.audio_path.name,
            "selected_soundfont": conditioning.soundfont,
            "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "tool_versions": tool_versions,
            "checkpoint": checkpoint_path.name if checkpoint_path else None,
            "checkpoint_available": checkpoint_path is not None,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
            "fallback_to_base": not inference.checkpoint_loaded,
            "model_name": inference.model_name,
            "checkpoint_loaded": inference.checkpoint_loaded,
            "checkpoint_warning": checkpoint_warning,
            "generation_lock_wait_seconds": timings["generation_lock_wait"],
            "requested_autocast_dtype": generated.requested_autocast_dtype,
            "actual_autocast_dtype": generated.actual_autocast_dtype,
            "autocast_fallback_used": generated.autocast_fallback_used,
            "execution_device": actual_device,
            "realtime_factor": timings["realtime_factor"],
            "conditioning_duration_seconds": generated.conditioning_duration_seconds,
            "generated_duration_seconds": generated.generated_duration_seconds,
            "generation_strategy": generated.generation_strategy,
            "extend_stride": generated.extend_stride,
            "timings_seconds": timings,
            "gpu_diagnostics": {
                "selected_device": gpu_before["selected_device"],
                "cuda_available": gpu_before["cuda_available"],
                "gpu_name": gpu_before["gpu_name"],
                "allocated_memory_before_bytes": gpu_before["allocated_memory_bytes"],
                "allocated_memory_after_bytes": gpu_after["allocated_memory_bytes"],
            },
        }
        metadata_path = workspace / "metadata.json"
        metadata_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        _schedule_cleanup(workspace)

        return {
            "request_id": workspace.name,
            "audio_url": f"/download/audio/{workspace.name}/{output_mp3_path.name}",
            "prompt_soundfont": soundfont,
            "prompt_mode": "audio",
            "conditioning_source": "baseline_remapped_mp3",
            "conditioning_midi": conditioning.midi_path.name,
            "conditioning_audio": conditioning.audio_path.name,
            "conditioning_midi_url": f"/download/midi/{workspace.name}/{conditioning.midi_path.name}",
            "conditioning_audio_url": f"/download/audio/{workspace.name}/{conditioning.audio_path.name}",
            "selected_soundfont": soundfont,
            "classifications": {str(ch): {"program": prog, "name": name} for ch, (prog, name) in conditioning.classifications.items()},
            "model_name": inference.model_name,
            "checkpoint": provenance["checkpoint"],
            "checkpoint_loaded": inference.checkpoint_loaded,
            "timings_seconds": timings,
            "generation_lock_wait_seconds": timings["generation_lock_wait"],
            "requested_autocast_dtype": generated.requested_autocast_dtype,
            "actual_autocast_dtype": generated.actual_autocast_dtype,
            "autocast_fallback_used": generated.autocast_fallback_used,
            "execution_device": actual_device,
            "realtime_factor": timings["realtime_factor"],
            "conditioning_duration_seconds": generated.conditioning_duration_seconds,
            "generated_duration_seconds": generated.generated_duration_seconds,
            "generation_strategy": generated.generation_strategy,
            "extend_stride": generated.extend_stride,
            "visualization": None,
            "method": "musicgen_ml",
            "logs": processing_logs,
            "metadata_url": f"/download/metadata/{workspace.name}",
            "metadata": provenance,
        }

    except CheckpointIncompatibleError as exc:
        shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(422, detail=error_body(
            str(exc), code="CHECKPOINT_INCOMPATIBLE", headline="Incompatible MusicGen checkpoint",
            next_step="Retrain the checkpoint using the same MusicGen Melody architecture, or explicitly enable base-model fallback.",
        )) from exc
    except ConditioningDecodeError as exc:
        shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(500, detail=error_body("Could not decode the remapped MP3 for MusicGen.", code="CONDITIONING_DECODE_FAILED", debug=str(exc))) from exc
    except HTTPException:
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(
            500,
            detail=error_body(
                "ML generation failed. Check logs or try again.",
                code="PROCESSING_ERROR",
                debug=str(e),
            ),
        )
    finally:
        _active_ml_workspaces.discard(workspace)


async def _run_job(job, workspace, input_basename, soundfont, started_at, prepared_at):
    job.update(status="running")
    try:
        result = await _generate_ml(
            workspace, input_basename, soundfont, started_at, prepared_at, job
        )
        _set_stage(job, "complete", 100, "Generation complete")
        job.update(status="complete", result=result, queue_position=None)
    except Exception as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else error_body(
            "ML generation failed. Check logs or try again.", code="PROCESSING_ERROR", debug=str(exc)
        )
        job.update(status="failed", message="Generation failed", current_message="Generation failed", error=detail)
    finally:
        asyncio.get_running_loop().call_later(1800, _jobs.pop, job["job_id"], None)


@router.post("/remaster_ml")
async def remaster_ml(
    file: UploadFile | None = File(None),
    soundfont: str = Form("snes"),
):
    """Generate audio using MusicGen conditioned on a MIDI file."""
    started_at = time.perf_counter()
    workspace, input_basename, soundfont = await _prepare_ml_request(
        file, soundfont
    )
    prepared_at = time.perf_counter()
    return await _generate_ml(workspace, input_basename, soundfont, started_at, prepared_at)


@router.post("/remaster_ml/jobs", status_code=202)
async def submit_ml_job(
    file: UploadFile | None = File(None),
    soundfont: str = Form("snes"),
):
    started_at = time.perf_counter()
    workspace, input_basename, soundfont = await _prepare_ml_request(
        file, soundfont
    )
    prepared_at = time.perf_counter()
    job_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "current_stage": "queued",
        "progress": 0,
        "message": "Queued for generation",
        "current_message": "Queued for generation",
        "created_at": created_at,
        "queue_position": None,
        "generation_lock_wait_seconds": 0.0,
        "active_generation_job_id": None,
        "error": None,
        "result": None,
    }
    _jobs[job_id] = job
    task = asyncio.create_task(_run_job(
        job, workspace, input_basename, soundfont, started_at, prepared_at
    ))
    _job_tasks.add(task)
    task.add_done_callback(_job_tasks.discard)
    return _job_response(job)


@router.get("/remaster_ml/jobs/{job_id}")
async def get_ml_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, detail=error_body("ML job not found or expired.", code="JOB_NOT_FOUND"))
    return _job_response(job)

"""FastAPI backend for MIDI remastering."""

import asyncio
import json
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the backend directory (no-op if file absent)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import mido
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.audio_renderer import check_dependencies, get_tool_versions, render_midi_to_audio
from src.instrument_mapper import get_channel_classifications, remap_midi
from src.midi_editor import MidiEditError, edit_remapped_midi
from src.midi_edits import (
    apply_channel_overrides,
    build_editor_analysis,
    build_visualization_payload,
    parse_channel_overrides,
)
from src.schema import (
    error_body,
    is_allowed_content_type,
    is_allowed_extension,
    is_safe_download_filename,
    is_safe_request_id,
    MAX_UPLOAD_BYTES,
    safe_midi_input_basename,
    validate_soundfont_id,
)
from src.log_events import log_event
from src.soundfonts import VALID_IDS, get_soundfont_path, list_soundfonts as list_soundfonts_options

logger = logging.getLogger(__name__)
_midi_edit_lock = asyncio.Lock()

@asynccontextmanager
async def _lifespan(app):
    """Application lifespan: start background cleanup task, cancel it on shutdown."""
    task = asyncio.create_task(cleanup_old_files())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="MIDI Remastering API", version="0.4.0", lifespan=_lifespan)


async def _http_exception_handler(request, exc: HTTPException):
    """Return consistent error JSON: { detail, code? }. Backward-compatible when detail is str."""
    if isinstance(exc.detail, dict) and "detail" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc.detail)})


app.add_exception_handler(HTTPException, _http_exception_handler)

# Mount ML router
_ml_available_fn = lambda: False
_ml_available_styles_fn = lambda: []
try:
    from src.api_ml import (
        router as ml_router,
        get_ml_availability,
        get_ml_available_styles,
        get_ml_diagnostics,
    )
    app.include_router(ml_router, prefix="/api", tags=["ML Generation"])
    _ml_available_fn = get_ml_availability
    _ml_available_styles_fn = get_ml_available_styles
    _ml_diagnostics_fn = get_ml_diagnostics
    print("[API] ML router mounted at /api/remaster_ml")
except ImportError as e:
    print(f"[API] ML router not available: {e}")
    _ml_diagnostics_fn = lambda: {
        "torch_available": False,
        "torch_error": None,
        "audiocraft_available": False,
        "audiocraft_error": None,
        "checkpoint_available": False,
        "checkpoint_path": None,
        "checkpoint_loaded": False,
        "fallback_to_base": True,
        "ml_available": False,
        "ml_reason": "ML router unavailable. Install backend/requirements-ml.txt and AudioCraft.",
        "recommended_action": "Install the ML dependencies and AudioCraft, then restart the backend.",
        "reason": "ML router unavailable. Install backend/requirements-ml.txt and AudioCraft.",
    }

# Capabilities: single source for frontend (health); must match schema.MAX_UPLOAD_BYTES
DEFAULT_MAX_UPLOAD_BYTES = MAX_UPLOAD_BYTES

# CORS: Read from env, safe defaults for dev. Production: set CORS_ORIGINS env var.
# Safe default: only localhost (prevents accidental open CORS in production)
_cors_origins_env = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
_cors_origins = [origin.strip() for origin in _cors_origins_env.split(",") if origin.strip()]
# Never allow ["*"] with credentials (security risk)
if "*" in _cors_origins:
    _cors_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
    print("[WARN] CORS_ORIGINS contains '*', falling back to localhost only for security")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BACKEND_ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = BACKEND_ROOT / "temp_uploads"
TEMP_DIR.mkdir(exist_ok=True)
_active_ml_workspaces: set[Path] = set()


async def cleanup_old_files():
    """Clean up old workspaces: age > 1 hour, or if TEMP_DIR exceeds size limit."""
    MAX_TEMP_SIZE_MB = 500  # Clean aggressively if temp dir exceeds 500 MB
    while True:
        now = datetime.now()
        total_size_mb = 0
        items_to_clean = []
        for item in TEMP_DIR.iterdir():
            if item.is_dir() and item not in _active_ml_workspaces:
                try:
                    age = now - datetime.fromtimestamp(item.stat().st_mtime)
                    # Calculate size
                    size_bytes = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
                    size_mb = size_bytes / (1024 * 1024)
                    total_size_mb += size_mb
                    # Mark for cleanup if old OR if we're over limit
                    if age > timedelta(hours=1):
                        items_to_clean.append((item, age))
                except Exception:
                    pass
        # If over limit, clean oldest first
        if total_size_mb > MAX_TEMP_SIZE_MB:
            items_to_clean.sort(key=lambda x: x[1], reverse=True)
            # Clean until we're under 80% of limit
            for item, _ in items_to_clean:
                if total_size_mb <= MAX_TEMP_SIZE_MB * 0.8:
                    break
                try:
                    shutil.rmtree(item, ignore_errors=True)
                    # Recalculate (approximate)
                    total_size_mb *= 0.9  # Rough estimate after deletion
                except Exception:
                    pass
        else:
            # Normal cleanup: age > 1 hour
            for item, _ in items_to_clean:
                try:
                    shutil.rmtree(item, ignore_errors=True)
                except Exception:
                    pass
        await asyncio.sleep(300)


# Startup is handled by the lifespan context manager above.


def create_workspace() -> Path:
    workspace = TEMP_DIR / uuid.uuid4().hex
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _normalize_soundfont_id(value: str | None, default: str = "snes") -> str:
    soundfont = (value or "").strip().lower()
    return validate_soundfont_id(soundfont or default)


def _normalize_source_style(value: str | None) -> str | None:
    source_style = (value or "").strip().lower() or None
    return validate_soundfont_id(source_style) if source_style else None


async def _parse_uploaded_midi(file: UploadFile, workspace: Path) -> tuple[str, Path, mido.MidiFile]:
    input_basename = safe_midi_input_basename(file.filename or "input.mid")
    input_path = workspace / input_basename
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
                        f"File exceeds maximum size ({DEFAULT_MAX_UPLOAD_BYTES // (1024*1024)} MiB).",
                        code="PAYLOAD_TOO_LARGE",
                    ),
                )
            output_file.write(chunk)
    try:
        midi = await asyncio.wait_for(
            asyncio.to_thread(mido.MidiFile, input_path),
            timeout=30.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            400,
            detail=error_body(
                "MIDI file parsing timed out. File may be corrupt or too complex.",
                code="MIDI_PARSE_TIMEOUT",
            ),
        )
    return input_basename, input_path, midi


def _get_workspace(request_id: str) -> Path:
    if not is_safe_request_id(request_id):
        raise HTTPException(400, detail=error_body("Invalid request_id.", code="INVALID_REQUEST_ID"))
    workspace = TEMP_DIR / request_id
    if not workspace.exists() or not workspace.is_dir():
        raise HTTPException(404, detail=error_body("Workspace not found or expired.", code="WORKSPACE_NOT_FOUND"))
    return workspace


def _get_workspace_metadata(workspace: Path) -> dict:
    metadata_path = workspace / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _get_workspace_input_path(workspace: Path) -> Path:
    metadata = _get_workspace_metadata(workspace)
    input_filename = metadata.get("input_filename")
    if isinstance(input_filename, str):
        candidate = workspace / safe_midi_input_basename(input_filename)
        if candidate.exists():
            return candidate

    # Keep filtering historical remaps so they cannot be mistaken for original uploads.
    candidates = sorted(
        p for p in workspace.glob("*.mid*")
        if not p.name.upper().startswith(("SNESREMAP_", "GBAREMAP_", "NDSREMAP_", "PS2REMAP_", "WIIREMAP_", "ML_"))
    )
    if candidates:
        return candidates[0]
    raise HTTPException(404, detail=error_body("Original MIDI not found in workspace.", code="INPUT_MIDI_NOT_FOUND"))


def _schedule_cleanup(workspace: Path):
    async def delayed_cleanup():
        await asyncio.sleep(1800)
        shutil.rmtree(workspace, ignore_errors=True)

    asyncio.create_task(delayed_cleanup())


@app.post("/api/remaster/analyze")
async def analyze_remaster(
    file: UploadFile = File(...),
    soundfont: str = Form("snes"),
    source_style: str | None = Form(None),
):
    soundfont = _normalize_soundfont_id(soundfont)
    source_style = _normalize_source_style(source_style)

    if not is_allowed_extension(file.filename or ""):
        raise HTTPException(
            400,
            detail=error_body(
                f"Only {', '.join(('.mid', '.midi'))} files accepted",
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
    try:
        input_basename, _input_path, midi = await _parse_uploaded_midi(file, workspace)
        processing_logs = [
            log_event("info", "upload", "File received and saved"),
            log_event("info", "analyze", "MIDI analyzed for advanced editing"),
        ]
        analysis = build_editor_analysis(midi, soundfont, source_style=source_style)
        provenance = {
            "input_filename": input_basename,
            "mode": "analysis",
            "style": soundfont,
            "source_style": source_style,
            "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "tool_versions": get_tool_versions(),
        }
        (workspace / "metadata.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        _schedule_cleanup(workspace)
        return {
            "request_id": workspace.name,
            "soundfont": soundfont,
            "source_style": source_style,
            "input_filename": input_basename,
            "channels": analysis["channels"],
            "notes": analysis["notes"],
            "duration_seconds": midi.length,
            "ticks_per_beat": midi.ticks_per_beat,
            "tempo": analysis["tempo"],
            "available_programs": analysis["available_programs"],
            "preserve_compatible_programs": analysis["preserve_compatible_programs"],
            "logs": processing_logs,
            "metadata": provenance,
        }
    except HTTPException:
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(
            500,
            detail=error_body(
                "Analysis error. Check logs or try again.",
                code="ANALYSIS_ERROR",
                debug=str(e),
            ),
        )


@app.get("/api/soundfonts")
async def list_soundfonts():
    options = list_soundfonts_options()
    return options


@app.post("/api/remaster")
async def remaster(
    file: UploadFile | None = File(None),
    soundfont: str = Form("snes"),
    source_style: str | None = Form(None),
    request_id: str | None = Form(None),
    channel_overrides: str | None = Form(None),
):
    soundfont = _normalize_soundfont_id(soundfont)
    source_style = _normalize_source_style(source_style)
    preserve_compatible_programs = source_style == soundfont

    if file is None and not request_id:
        raise HTTPException(
            400,
            detail=error_body("Provide a MIDI file or a request_id from analysis.", code="MISSING_INPUT"),
        )

    if file is not None and not is_allowed_extension(file.filename or ""):
        raise HTTPException(
            400,
            detail=error_body(
                f"Only {', '.join(('.mid', '.midi'))} files accepted",
                code="INVALID_EXTENSION",
            ),
        )
    if file is not None and not is_allowed_content_type(file.content_type):
        raise HTTPException(
            415,
            detail=error_body(
                "Content-Type not allowed for upload. Use audio/midi or application/octet-stream.",
                code="INVALID_CONTENT_TYPE",
            ),
        )
    workspace = create_workspace() if file is not None else _get_workspace(request_id or "")

    try:
        if file is not None:
            input_basename, input_path, midi = await _parse_uploaded_midi(file, workspace)
            processing_logs = [log_event("info", "upload", "File received and saved")]
        else:
            input_path = _get_workspace_input_path(workspace)
            input_basename = input_path.name
            midi = await asyncio.wait_for(asyncio.to_thread(mido.MidiFile, input_path), timeout=30.0)
            processing_logs = [log_event("info", "upload", "Using analyzed MIDI workspace")]

        overrides = parse_channel_overrides(channel_overrides)
        if overrides:
            midi = apply_channel_overrides(midi, overrides)
            processing_logs.append(log_event("info", "edit", f"Applied advanced edits to {len(overrides)} channel(s)"))

        classifications = get_channel_classifications(
            midi,
            soundfont_id=soundfont,
            preserve_compatible_programs=preserve_compatible_programs,
        )
        processing_logs.append(log_event("info", "classify", "Channels classified"))

        output_midi = remap_midi(
            midi,
            soundfont_id=soundfont,
            preserve_compatible_programs=preserve_compatible_programs,
        )
        stem = Path(input_basename).stem
        safe_stem = "".join(c for c in stem if c.isalnum() or c in "-_")
        safe_stem = safe_stem[:200] or "song"
        output_filename = f"{soundfont.upper()}remap_{safe_stem}.mid"
        output_path = workspace / output_filename
        output_midi.save(str(output_path))
        processing_logs.append(log_event("info", "render", "MIDI remapped to soundfont"))

        output_note_count = sum(
            1
            for track in output_midi.tracks
            for msg in track
            if getattr(msg, "type", None) == "note_on"
            and getattr(msg, "velocity", 0) > 0
        )
        print(f"[Visualization] remapped MIDI path: {output_path}")
        print(f"[Visualization] remapped MIDI exists: {output_path.exists()}")
        print(f"[Visualization] remapped note count: {output_note_count}")
        logger.info("[Visualization] source MIDI: remapped output")
        logger.info("[Visualization] output path: %s", output_path)
        logger.info("[Visualization] file exists: %s", output_path.exists())

        soundfont_path = get_soundfont_path(soundfont)
        audio_url = None
        audio_error = None
        if soundfont_path.exists():
            try:
                # Rely on subprocess-level timeouts inside render_midi_to_audio
                # (FluidSynth: 120 s, LAME: 90 s) rather than asyncio.wait_for.
                # On Python 3.12+, wait_for + to_thread hangs until the thread
                # exits regardless of the timeout, making it ineffective here.
                audio_path = await asyncio.to_thread(
                    render_midi_to_audio,
                    output_path,
                    soundfont_path,
                    "mp3",
                    False,
                    0.35,
                )
                audio_url = f"/download/audio/{workspace.name}/{audio_path.name}?sf={soundfont}"
                processing_logs.append(log_event("info", "encode", "Audio rendered to MP3"))
            except Exception as e:
                audio_error = str(e) if str(e) else "Audio rendering failed."
                processing_logs.append(
                    log_event("warn", "encode", "Audio rendering failed", debug=str(e))
                )
        else:
            audio_error = f"Soundfont not found: {soundfont_path.name}"
            processing_logs.append(log_event("warn", "encode", audio_error))

        visualization = None
        visualization_error = None
        try:
            if not output_path.exists():
                raise FileNotFoundError(f"Remapped MIDI was not saved: {output_path}")
            saved_remapped_midi = mido.MidiFile(str(output_path))
            saved_note_count = sum(
                1
                for track in saved_remapped_midi.tracks
                for msg in track
                if getattr(msg, "type", None) == "note_on"
                and getattr(msg, "velocity", 0) > 0
            )
            if saved_note_count == 0:
                raise ValueError("Remapped MIDI contains zero note events")
            visualization = build_visualization_payload(
                saved_remapped_midi,
                soundfont_id=soundfont,
                source="remapped",
            )
            logger.info(
                "[Visualization] note count: %d",
                len(visualization["notes"]),
            )
            logger.info(
                "[Visualization] channel count: %d",
                len(visualization["channels"]),
            )
        except Exception as exc:
            visualization_error = (
                f"Could not build remapped MIDI visualization from {output_path}: "
                f"{type(exc).__name__}: {exc}"
            )
            logger.exception("[Visualization] generation failed")
            processing_logs.append(
                log_event("warn", "visualize", "Visualization generation failed", debug=str(exc))
            )

        _schedule_cleanup(workspace)

        tool_versions = get_tool_versions()
        previous_metadata = _get_workspace_metadata(workspace)
        provenance = {
            "input_filename": input_basename,
            "mode": "baseline",
            "style": soundfont,
            "original_remapped_midi": output_filename,
            "current_remapped_midi": output_filename,
            "source_style": source_style,
            "preserve_compatible_programs": preserve_compatible_programs,
            "source_request_id": request_id,
            "applied_overrides": {str(k): v for k, v in overrides.items()},
            "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "tool_versions": tool_versions,
        }
        metadata_path = workspace / "metadata.json"
        metadata_path.write_text(json.dumps({**previous_metadata, **provenance}, indent=2), encoding="utf-8")

        return {
            "request_id": workspace.name,
            "midi_url": f"/download/midi/{workspace.name}/{output_filename}",
            "audio_url": audio_url,
            "audio_error": audio_error,
            "soundfont": soundfont,
            "visualization": visualization,
            "visualization_error": visualization_error,
            "classifications": {
                str(ch): {"program": prog, "name": name}
                for ch, (prog, name) in classifications.items()
            },
            "logs": processing_logs,
            "metadata_url": f"/download/metadata/{workspace.name}",
            "metadata": provenance,
        }
    except HTTPException:
        if file is not None:
            shutil.rmtree(workspace, ignore_errors=True)
        raise
    except Exception as e:
        if file is not None:
            shutil.rmtree(workspace, ignore_errors=True)
        raise HTTPException(
            500,
            detail=error_body(
                "Processing error. Check logs or try again.",
                code="PROCESSING_ERROR",
                debug=str(e),
            ),
        )


def _edit_source_path(workspace: Path, metadata: dict, soundfont: str) -> Path:
    filename = metadata.get("current_remapped_midi")
    if filename is not None:
        if (not isinstance(filename, str) or "/" in filename or "\\" in filename
                or not filename.upper().startswith(f"{soundfont.upper()}REMAP_") or not filename.endswith(".mid")):
            raise HTTPException(400, detail=error_body("Invalid remapped MIDI version.", code="INVALID_REMAP_VERSION"))
        candidate = workspace / filename
        if candidate.is_file():
            return candidate
        raise HTTPException(404, detail=error_body("Remapped MIDI version not found.", code="REMAPPED_MIDI_NOT_FOUND"))
    input_filename = metadata.get("input_filename")
    if isinstance(input_filename, str):
        stem = Path(input_filename).stem
        safe_stem = "".join(character for character in stem if character.isalnum() or character in "-_")[:200] or "song"
        candidate = workspace / f"{soundfont.upper()}remap_{safe_stem}.mid"
        if candidate.is_file():
            return candidate
    raise HTTPException(404, detail=error_body("Remapped MIDI file not found in workspace.", code="REMAPPED_MIDI_NOT_FOUND"))


@app.post("/api/remaster/{request_id}/edit")
async def edit_remaster(request_id: str, request: Request):
    workspace = _get_workspace(request_id)
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(400, detail=error_body("Request body must be valid JSON.", code="INVALID_EDIT_REQUEST"))
    if not isinstance(body, dict) or set(body) != {"operations"}:
        raise HTTPException(400, detail=error_body("Request body must contain an operations array.", code="INVALID_EDIT_REQUEST"))

    async with _midi_edit_lock:
        metadata = _get_workspace_metadata(workspace)
        soundfont = _normalize_soundfont_id(metadata.get("style"))
        source_path = _edit_source_path(workspace, metadata, soundfont)
        try:
            source_midi = await asyncio.to_thread(mido.MidiFile, str(source_path))
            edited_midi = await asyncio.to_thread(edit_remapped_midi, source_midi, body["operations"])
        except MidiEditError as exc:
            raise HTTPException(400, detail=error_body(str(exc), code=exc.code))
        except Exception as exc:
            raise HTTPException(422, detail=error_body("Could not load or edit remapped MIDI.", code="REMAPPED_MIDI_INVALID", debug=str(exc)))

        original_filename = metadata.get("original_remapped_midi") or source_path.name
        if (not isinstance(original_filename, str) or "/" in original_filename or "\\" in original_filename
                or not original_filename.upper().startswith(f"{soundfont.upper()}REMAP_") or not original_filename.endswith(".mid")):
            raise HTTPException(400, detail=error_body("Invalid original MIDI version.", code="INVALID_REMAP_VERSION"))
        original_path = workspace / original_filename
        output_stem = "".join(character for character in original_path.stem if character.isascii() and (character.isalnum() or character in "-_"))
        version = 1
        while (workspace / f"{output_stem}_edited_{version}.mid").exists():
            version += 1
        output_path = workspace / f"{output_stem}_edited_{version}.mid"
        try:
            with output_path.open("xb") as output_file:
                edited_midi.save(file=output_file)
            saved_midi = await asyncio.to_thread(mido.MidiFile, str(output_path))
            try:
                visualization = build_visualization_payload(saved_midi, soundfont_id=soundfont, source="remapped")
            except ValueError as exc:
                if str(exc) != "MIDI contains no extractable note events":
                    raise
                visualization = {"source": "remapped", "soundfont": soundfont, "ticks_per_beat": saved_midi.ticks_per_beat,
                                 "duration_seconds": float(saved_midi.length), "channels": [], "notes": []}
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(500, detail=error_body("Could not save edited MIDI.", code="EDIT_SAVE_FAILED", debug=str(exc)))

        logs = [log_event("info", "edit", f"Applied {len(body['operations'])} MIDI edit operation(s)")]
        audio_url = None
        audio_error = None
        soundfont_path = get_soundfont_path(soundfont)
        if soundfont_path.exists():
            try:
                audio_path = await asyncio.to_thread(render_midi_to_audio, output_path, soundfont_path, "mp3", False, 0.35)
                audio_url = f"/download/audio/{workspace.name}/{audio_path.name}?sf={soundfont}"
                logs.append(log_event("info", "encode", "Edited MIDI rendered to MP3"))
            except Exception as exc:
                audio_error = str(exc) or "Audio rendering failed."
                logs.append(log_event("warn", "encode", "Audio rendering failed", debug=str(exc)))
        else:
            audio_error = f"Soundfont not found: {soundfont_path.name}"
            logs.append(log_event("warn", "encode", audio_error))

        metadata.update({"original_remapped_midi": original_filename, "current_remapped_midi": output_path.name,
                         "edit_version": version, "edit_source_midi": source_path.name})
        (workspace / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        classifications = {
            str(channel["channel"]): {"program": channel["program"], "name": channel["instrument_name"]}
            for channel in visualization["channels"]
        }
        return {"request_id": workspace.name, "midi_url": f"/download/midi/{workspace.name}/{output_path.name}",
                "audio_url": audio_url, "audio_error": audio_error, "soundfont": soundfont,
                "visualization": visualization, "classifications": classifications, "logs": logs,
                "metadata_url": f"/download/metadata/{workspace.name}", "metadata": metadata}


@app.get("/api/remaster/{request_id}/visualization")
async def remaster_visualization(request_id: str):
    """Return visualization data extracted from a saved remapped MIDI."""
    workspace = _get_workspace(request_id)
    candidates = sorted(
        path for path in workspace.glob("*remap*.mid*")
        if path.is_file()
    )
    if not candidates:
        raise HTTPException(
            404,
            detail=error_body(
                "Remapped MIDI file not found in workspace.",
                code="REMAPPED_MIDI_NOT_FOUND",
            ),
        )
    remapped_path = candidates[0]
    metadata = _get_workspace_metadata(workspace)
    soundfont = _normalize_soundfont_id(metadata.get("style"))
    try:
        remapped_midi = mido.MidiFile(str(remapped_path))
    except Exception as exc:
        raise HTTPException(
            422,
            detail=error_body(
                f"Could not load remapped MIDI: {type(exc).__name__}: {exc}",
                code="REMAPPED_MIDI_INVALID",
            ),
        )
    note_count = sum(
        1
        for track in remapped_midi.tracks
        for msg in track
        if getattr(msg, "type", None) == "note_on"
        and getattr(msg, "velocity", 0) > 0
    )
    if note_count == 0:
        raise HTTPException(
            422,
            detail=error_body(
                "Remapped MIDI contains zero note events.",
                code="REMAPPED_MIDI_EMPTY",
            ),
        )
    try:
        visualization = build_visualization_payload(
            remapped_midi,
            soundfont_id=soundfont,
            source="remapped",
        )
    except Exception as exc:
        raise HTTPException(
            422,
            detail=error_body(
                f"Could not extract remapped MIDI visualization: {type(exc).__name__}: {exc}",
                code="VISUALIZATION_EXTRACTION_FAILED",
            ),
        )
    if not visualization["notes"]:
        raise HTTPException(
            422,
            detail=error_body(
                "Remapped MIDI note extraction returned zero notes.",
                code="VISUALIZATION_EMPTY",
            ),
        )
    return visualization


def _download_path(request_id: str, filename: str) -> Path:
    """Resolve download path; raise HTTPException if invalid or outside TEMP_DIR."""
    if not is_safe_request_id(request_id):
        raise HTTPException(
            400,
            detail=error_body("Invalid request_id.", code="INVALID_REQUEST_ID"),
        )
    if not is_safe_download_filename(filename):
        raise HTTPException(
            400,
            detail=error_body("Invalid filename.", code="INVALID_FILENAME"),
        )
    base = TEMP_DIR.resolve()
    path = (TEMP_DIR / request_id / filename).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        raise HTTPException(
            404,
            detail=error_body("File not found or expired.", code="NOT_FOUND"),
        )
    if not path.exists() or not path.is_file():
        raise HTTPException(
            404,
            detail=error_body("File not found or expired.", code="NOT_FOUND"),
        )
    return path


@app.get("/download/midi/{request_id}/{filename}")
async def download_midi(request_id: str, filename: str):
    path = _download_path(request_id, filename)
    return FileResponse(path, media_type="audio/midi", filename=filename)


@app.head("/download/midi/{request_id}/{filename}")
async def head_download_midi(request_id: str, filename: str):
    path = _download_path(request_id, filename)
    return FileResponse(path, media_type="audio/midi", filename=filename)


@app.get("/download/metadata/{request_id}")
async def download_metadata(request_id: str):
    path = _download_path(request_id, "metadata.json")
    return FileResponse(path, media_type="application/json", filename="metadata.json")


@app.get("/download/audio/{request_id}/{filename}")
async def download_audio(request_id: str, filename: str):
    path = _download_path(request_id, filename)
    return FileResponse(path, media_type="audio/mpeg", filename=filename)


@app.get("/health")
async def health():
    """Single capabilities endpoint: status, deps, ML, styles, max upload size."""
    deps = check_dependencies()
    ml_available = _ml_available_fn()
    available_styles = sorted(VALID_IDS)
    ml_available_styles = _ml_available_styles_fn()
    ml_diagnostics = _ml_diagnostics_fn()
    return {
        "status": "ok",
        "dependencies": deps,
        "ml_available": ml_available,
        "available_styles": available_styles,
        "ml_available_styles": ml_available_styles,
        **ml_diagnostics,
        "max_upload_bytes": DEFAULT_MAX_UPLOAD_BYTES,
    }

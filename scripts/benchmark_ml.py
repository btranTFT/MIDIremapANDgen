#!/usr/bin/env python3
"""Run reproducible, real-GPU benchmarks of the application MusicGen pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import mido

from src import api_ml, audio_renderer, ml_inference
from src.instrument_mapper import remap_midi
from src.ml_inference import (
    decode_audio_prompt,
    get_device_diagnostics,
    get_inference_engine,
    get_model_config,
)
from src.soundfonts import get_soundfont_path

SUPPORTED_SOUNDFONTS = ("snes", "gba", "nds", "wii")


def positive_stride(value: str) -> float:
    try:
        stride = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("stride must be a positive number of seconds") from exc
    if stride <= 0:
        raise argparse.ArgumentTypeError("stride must be a positive number of seconds")
    return stride


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark MIDI remapping, conditioning, and full-length MusicGen Melody generation on CUDA."
    )
    parser.add_argument("midi_path", type=Path, help="input MIDI file")
    parser.add_argument("--soundfont", required=True, choices=SUPPORTED_SOUNDFONTS)
    parser.add_argument("--checkpoint", required=True, type=Path, help="compatible MusicGen Melody checkpoint")
    parser.add_argument(
        "--extend-stride",
        nargs="+",
        type=positive_stride,
        default=[18.0],
        metavar="SECONDS",
        help="one or more continuation strides; pass 18 24 to compare both (default: 18)",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for conditioning files, outputs, and JSON")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip one unmeasured full-duration warm-up generation per stride",
    )
    args = parser.parse_args(argv)
    args.extend_stride = list(dict.fromkeys(args.extend_stride))
    return args


def preflight(args: argparse.Namespace) -> tuple[Path, Path, str, str]:
    if not args.midi_path.is_file():
        raise RuntimeError(f"MIDI input does not exist: {args.midi_path}")
    if args.midi_path.suffix.lower() not in {".mid", ".midi"}:
        raise RuntimeError("MIDI input must have a .mid or .midi extension.")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise RuntimeError(f"MusicGen checkpoint is unavailable: {checkpoint_path}")

    if ml_inference.torch is None:
        raise RuntimeError(f"PyTorch is unavailable: {ml_inference._TORCH_IMPORT_ERROR or 'import failed'}")
    if not ml_inference._AUDIOCRAFT_AVAILABLE:
        raise RuntimeError(
            "AudioCraft is unavailable: "
            f"{ml_inference._AUDIOCRAFT_IMPORT_ERROR or 'import failed'}. "
            "Install the ML dependencies before running a real-GPU benchmark."
        )
    torch = ml_inference.torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this benchmark requires a real CUDA GPU.")

    dependencies = audio_renderer.check_dependencies()
    missing = [name for name, available in dependencies.items() if not available]
    if missing:
        raise RuntimeError(
            "Required audio tools are unavailable: " + ", ".join(missing) +
            ". Install FluidSynth and LAME and ensure both executables are on PATH."
        )

    soundfont_path = get_soundfont_path(args.soundfont)
    if not soundfont_path.is_file():
        raise RuntimeError(f"SoundFont file is unavailable for {args.soundfont.upper()}: {soundfont_path}")

    os.environ["MUSICGEN_DEVICE"] = "cuda"
    os.environ["MUSICGEN_CHECKPOINT_PATH"] = str(checkpoint_path)
    if ml_inference.get_checkpoint_path(args.soundfont) != checkpoint_path:
        raise RuntimeError(f"Configured checkpoint was not selected: {checkpoint_path}")
    model_name = get_model_config("audio")["model_name"]
    diagnostics = get_device_diagnostics("cuda")
    if not diagnostics["cuda_available"]:
        raise RuntimeError("CUDA diagnostics could not confirm an available CUDA device.")
    return checkpoint_path, soundfont_path, model_name, str(diagnostics["gpu_name"])


def prepare_conditioning(args: argparse.Namespace, soundfont_path: Path) -> dict:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(
        character if character.isascii() and (character.isalnum() or character in "-_") else "_"
        for character in args.midi_path.stem
    ).strip("_")[:200] or "song"
    midi_output = output_dir / f"{args.soundfont.upper()}remap_{safe_stem}.mid"

    started = time.perf_counter()
    midi = mido.MidiFile(str(args.midi_path))
    remapped = remap_midi(midi, soundfont_id=args.soundfont)
    remapped.save(str(midi_output))
    remap_seconds = time.perf_counter() - started

    started = time.perf_counter()
    conditioning_mp3 = audio_renderer.render_midi_to_audio(
        midi_output,
        soundfont_path,
        "mp3",
        False,
        0.35,
    )
    render_seconds = time.perf_counter() - started

    started = time.perf_counter()
    decoded_prompt = decode_audio_prompt(conditioning_mp3)
    decode_seconds = time.perf_counter() - started

    return {
        "output_dir": output_dir,
        "safe_stem": safe_stem,
        "conditioning_midi": midi_output,
        "conditioning_mp3": conditioning_mp3,
        "decoded_prompt": decoded_prompt,
        "conditioning_duration_seconds": decoded_prompt.duration_seconds,
        "baseline_remap_seconds": remap_seconds,
        "conditioning_render_seconds": render_seconds,
        "mp3_decode_seconds": decode_seconds,
    }


async def run_stride(
    engine,
    args: argparse.Namespace,
    conditioning: dict,
    stride: float,
    model_name: str,
    checkpoint_path: Path,
    gpu_name: str,
    model_load_seconds: float,
) -> dict:
    os.environ["MUSICGEN_EXTEND_STRIDE"] = str(stride)
    output_dir: Path = conditioning["output_dir"]
    suffix = f"stride-{stride:g}s"
    wav_output = output_dir / f"ML_{args.soundfont.upper()}_{conditioning['safe_stem']}_{suffix}.wav"
    mp3_output = wav_output.with_suffix(".mp3")
    job = {"job_id": f"benchmark-{args.soundfont}-{stride:g}", "stage": "queued"}
    lock_wait_seconds = 0.0
    warmup_seconds = 0.0
    generated = None

    async with api_ml._generation_slot(job) as lock_wait_seconds:
        if engine.model is None:
            load_started = time.perf_counter()
            await asyncio.to_thread(engine.load_model)
            model_load_seconds = time.perf_counter() - load_started

        if not args.no_warmup:
            with tempfile.TemporaryDirectory(prefix="musicgen-warmup-", dir=output_dir) as temp_dir:
                warmup_output = Path(temp_dir) / "warmup.wav"
                warmup_started = time.perf_counter()
                await asyncio.to_thread(
                    engine.generate_from_audio,
                    conditioning["conditioning_mp3"],
                    warmup_output,
                    None,
                    conditioning["decoded_prompt"],
                )
                warmup_seconds = time.perf_counter() - warmup_started

        generation_started = time.perf_counter()
        generated = await asyncio.to_thread(
            engine.generate_from_audio,
            conditioning["conditioning_mp3"],
            wav_output,
            None,
            conditioning["decoded_prompt"],
        )
        generation_seconds = time.perf_counter() - generation_started

    encoding_started = time.perf_counter()
    await asyncio.to_thread(audio_renderer.convert_to_mp3, generated.path, mp3_output)
    encoding_seconds = time.perf_counter() - encoding_started

    total_seconds = sum((
        conditioning["baseline_remap_seconds"],
        conditioning["conditioning_render_seconds"],
        conditioning["mp3_decode_seconds"],
        lock_wait_seconds,
        model_load_seconds,
        generation_seconds,
        encoding_seconds,
    ))
    return {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "gpu_name": gpu_name,
        "cuda_available": bool(ml_inference.torch.cuda.is_available()),
        "autocast_dtype": generated.actual_autocast_dtype,
        "requested_autocast_dtype": generated.requested_autocast_dtype,
        "actual_autocast_dtype": generated.actual_autocast_dtype,
        "autocast_fallback_used": generated.autocast_fallback_used,
        "execution_device": str(getattr(engine, "actual_device", None) or engine.device),
        "conditioning_duration_seconds": generated.conditioning_duration_seconds,
        "generated_duration_seconds": generated.generated_duration_seconds,
        "extend_stride": generated.extend_stride,
        "baseline_remap_seconds": conditioning["baseline_remap_seconds"],
        "conditioning_render_seconds": conditioning["conditioning_render_seconds"],
        "mp3_decode_seconds": conditioning["mp3_decode_seconds"],
        "generation_lock_wait_seconds": lock_wait_seconds,
        "model_load_seconds": model_load_seconds,
        "musicgen_generation_seconds": generation_seconds,
        "audio_encoding_seconds": encoding_seconds,
        "total_job_seconds": total_seconds,
        "realtime_factor": generation_seconds / max(generated.generated_duration_seconds, 1e-9),
        "warmup_generation_seconds": warmup_seconds,
        "conditioning_midi": str(conditioning["conditioning_midi"]),
        "conditioning_mp3": str(conditioning["conditioning_mp3"]),
        "generated_wav": str(wav_output),
        "generated_mp3": str(mp3_output),
    }


async def run_benchmark(args: argparse.Namespace) -> Path:
    checkpoint_path, soundfont_path, model_name, gpu_name = preflight(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    conditioning = prepare_conditioning(args, soundfont_path)
    engine = get_inference_engine(args.soundfont, conditioning_type="audio")
    results = []
    model_load_seconds = 0.0

    for stride in args.extend_stride:
        result = await run_stride(
            engine,
            args,
            conditioning,
            stride,
            model_name,
            checkpoint_path,
            gpu_name,
            model_load_seconds,
        )
        model_load_seconds = 0.0
        results.append(result)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_midi": str(args.midi_path.expanduser().resolve()),
        "soundfont": args.soundfont,
        "conditioning_source": "baseline_remapped_mp3",
        "generation_mode": "MusicGen Melody audio conditioning",
        "warmup_enabled": not args.no_warmup,
        "results": results,
    }
    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return json_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        json_path = asyncio.run(run_benchmark(args))
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ML benchmark failed: {exc}", file=sys.stderr)
        return 2
    print(f"Benchmark results written to {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
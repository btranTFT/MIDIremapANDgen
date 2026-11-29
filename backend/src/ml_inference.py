"""ML inference module for MusicGen-based audio generation."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from src.soundfonts import list_soundfonts, normalize_soundfont_id
from src.audio_renderer import ConditioningDecodeError, decode_mp3_to_wav

try:
    import torch
except (ImportError, OSError) as exc:
    torch = None
    _TORCH_IMPORT_EXCEPTION = exc
    _TORCH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _TORCH_IMPORT_EXCEPTION = None
    _TORCH_IMPORT_ERROR = None

# Defer imports to allow startup without ML dependencies
_AUDIOCRAFT_AVAILABLE = False
try:
    from audiocraft.models import MusicGen
    _AUDIOCRAFT_AVAILABLE = True
except (ImportError, OSError) as exc:
    MusicGen = None
    _AUDIOCRAFT_IMPORT_EXCEPTION = exc
    _AUDIOCRAFT_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _AUDIOCRAFT_IMPORT_EXCEPTION = None
    _AUDIOCRAFT_IMPORT_ERROR = None


def _is_windows_policy_block(error: str | None) -> bool:
    return bool(error and "winerror 4551" in error.lower())


def _dependency_diagnostic(name: str, error: str | None) -> tuple[str, str]:
    """Return a precise user-facing explanation and next action for an import error."""
    if _is_windows_policy_block(error):
        return (
            f"{name} could not be loaded because a Windows Application Control policy "
            f"blocked one of its DLLs ({error}). This is not a missing dependency and "
            "reinstalling the package will not bypass the policy.",
            "Ask your administrator to review the Windows Application Control policy "
            f"for {name}. Do not disable or weaken Windows security controls. "
            "As an optional workaround, a CPU-only PyTorch environment may avoid "
            "the blocked CUDA DLL, but MusicGen will be substantially slower.",
        )
    return (
        f"{name} is unavailable ({error or 'unknown import error'}).",
        f"Install the ML dependencies with `python -m pip install -r "
        "backend/requirements-ml.txt` and install AudioCraft from its documented source.",
    )


def check_ml_dependencies(soundfont_id: Optional[str] = None) -> dict:
    """Check if ML dependencies are installed and model checkpoint exists."""
    result = {
        "torch": torch.__version__ if torch is not None else "unavailable",
        "audiocraft": _AUDIOCRAFT_AVAILABLE,
        "torch_error": _TORCH_IMPORT_ERROR,
        "audiocraft_error": _AUDIOCRAFT_IMPORT_ERROR,
    }
    
    if soundfont_id:
        # Check specific soundfont
        checkpoint_path = get_checkpoint_path(soundfont_id)
        result["checkpoint_exists"] = checkpoint_path is not None and checkpoint_path.exists()
        result["checkpoint_path"] = str(checkpoint_path) if checkpoint_path else None
    else:
        # Check all soundfonts
        available_soundfonts = []
        for sf_id in (soundfont["id"] for soundfont in list_soundfonts()):
            checkpoint_path = get_checkpoint_path(sf_id)
            if checkpoint_path and checkpoint_path.exists():
                available_soundfonts.append(sf_id)
        result["available_soundfonts"] = available_soundfonts
        result["checkpoint_exists"] = len(available_soundfonts) > 0
    
    return result


def get_ml_diagnostics(soundfont_id: str = "snes") -> dict:
    """Return user-facing ML capability diagnostics without loading a model."""
    checkpoint_path = get_checkpoint_path(soundfont_id)
    checkpoint_available = checkpoint_path is not None
    matching_engines = [
        engine for key, engine in tuple(_inference_instances.items())
        if len(key) == 4 and key[2] == soundfont_id
    ]
    checkpoint_loaded = any(
        getattr(engine, "checkpoint_loaded", False)
        and getattr(engine, "checkpoint_path", None) == checkpoint_path
        for engine in matching_engines
    )
    fallback_to_base = not checkpoint_available or any(
        getattr(engine, "fallback_to_base", False)
        and getattr(engine, "checkpoint_path", None) == checkpoint_path
        for engine in matching_engines
    )
    reasons: list[str] = []
    recommended_actions: list[str] = []
    if torch is None:
        torch_reason, torch_action = _dependency_diagnostic("Torch", _TORCH_IMPORT_ERROR)
        reasons.append(torch_reason)
        recommended_actions.append(torch_action)
    if not _AUDIOCRAFT_AVAILABLE:
        audiocraft_reason, audiocraft_action = _dependency_diagnostic(
            "AudioCraft", _AUDIOCRAFT_IMPORT_ERROR
        )
        reasons.append(audiocraft_reason)
        recommended_actions.append(audiocraft_action)
    if torch is not None and _AUDIOCRAFT_AVAILABLE:
        reason = "ML dependencies are available; checkpoints are optional because the base model can run."
        recommended_action = "No action required."
    elif reasons:
        reason = " ".join(reasons)
        recommended_action = " ".join(dict.fromkeys(recommended_actions))
    else:
        reason = "ML is unavailable for an unknown reason."
        recommended_action = "Review the backend logs for the ML import failure."
    return {
        "torch_available": torch is not None,
        "torch_error": _TORCH_IMPORT_ERROR,
        "audiocraft_available": _AUDIOCRAFT_AVAILABLE,
        "audiocraft_error": _AUDIOCRAFT_IMPORT_ERROR,
        "checkpoint_available": checkpoint_available,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_loaded": checkpoint_loaded,
        "fallback_to_base": fallback_to_base,
        "ml_available": torch is not None and _AUDIOCRAFT_AVAILABLE,
        "ml_reason": reason,
        "recommended_action": recommended_action,
        # Kept for older frontend clients.
        "reason": reason,
    }


def get_checkpoint_path(soundfont_id: str = "snes") -> Optional[Path]:
    """Get the path to the fine-tuned model checkpoint for a specific soundfont."""
    soundfont_id = normalize_soundfont_id(soundfont_id)
    env_path = os.getenv("MUSICGEN_CHECKPOINT_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path.replace("{soundfont}", soundfont_id)))

    repo_root = Path(__file__).resolve().parent.parent.parent
    mltraining_dir = repo_root / "MLtraining"
    filename = f"best_model_{soundfont_id}.pt"
    candidates.extend([
        mltraining_dir / "checkpoints" / filename,
        mltraining_dir / filename,
        repo_root / "checkpoints" / filename,
    ])
    if soundfont_id == "snes":
        candidates.append(mltraining_dir / "best_model.pt")

    return next((path for path in candidates if path.is_file()), None)


def get_model_config(conditioning_type: str = "audio") -> dict:
    """Get ML model configuration."""
    if conditioning_type != "audio":
        raise ValueError("MusicGen supports audio conditioning only.")
    model_name = os.getenv("MUSICGEN_MELODY_MODEL_NAME", "facebook/musicgen-melody")
    if model_name.strip().lower() == "facebook/musicgen-small":
        raise ValueError("MUSICGEN_MELODY_MODEL_NAME must identify an audio-conditioned melody model.")
    return {
        "model_name": model_name,
        "device": os.getenv(
            "MUSICGEN_DEVICE",
            "cuda" if torch is not None and torch.cuda.is_available() else "cpu",
        ),
        "top_k": int(os.getenv("MUSICGEN_TOP_K", "250")),
        "top_p": float(os.getenv("MUSICGEN_TOP_P", "0.0")),
        "temperature": float(os.getenv("MUSICGEN_TEMPERATURE", "1.0")),
    }


def get_device_diagnostics(device: str) -> dict:
    diagnostics = {
        "selected_device": str(device),
        "cuda_available": False,
        "gpu_name": None,
        "allocated_memory_bytes": None,
    }
    try:
        diagnostics["cuda_available"] = bool(torch is not None and torch.cuda.is_available())
        if diagnostics["cuda_available"]:
            cuda_device = device if str(device).startswith("cuda") else None
            diagnostics["gpu_name"] = torch.cuda.get_device_name(cuda_device)
            if cuda_device is not None:
                diagnostics["allocated_memory_bytes"] = int(torch.cuda.memory_allocated(cuda_device))
    except Exception:
        pass
    return diagnostics


def release_cuda_cache(device: str) -> None:
    try:
        if str(device).startswith("cuda") and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class CheckpointIncompatibleError(RuntimeError):
    """A checkpoint cannot be applied to the selected Melody architecture."""


@dataclass(frozen=True)
class AudioGenerationResult:
    path: Path
    conditioning_duration_seconds: float
    generated_duration_seconds: float
    generation_strategy: str
    extend_stride: float


def _validate_checkpoint(state_dict, model_state, model_name: str) -> None:
    invalid = not isinstance(state_dict, dict)
    if invalid:
        state_dict = {}
    missing = model_state.keys() - state_dict.keys()
    unexpected = state_dict.keys() - model_state.keys()
    mismatches = []
    for key in model_state.keys() & state_dict.keys():
        expected = getattr(model_state[key], "shape", None)
        actual = getattr(state_dict[key], "shape", None)
        if expected is None or actual is None or tuple(actual) != tuple(expected):
            mismatches.append(f"{key}: checkpoint {actual}, model {expected}")
    if invalid or missing or unexpected or mismatches or not state_dict:
        detail = "; ".join(sorted(mismatches)[:3])
        raise CheckpointIncompatibleError(
            "The checkpoint was trained for a different MusicGen architecture. "
            f"The current runtime model is {model_name} (MusicGen Melody; default facebook/musicgen-melody). "
            "The checkpoint must be retrained from the same Melody architecture. "
            f"Invalid or empty state dictionary: {invalid or not state_dict}; "
            f"missing keys: {len(missing)}; unexpected keys: {len(unexpected)}; "
            f"shape mismatches: {len(mismatches)}" + (f" ({detail})." if detail else ".")
        )


class MusicGenInference:
    """Wrapper for MusicGen model loading and inference."""
    
    def __init__(self, soundfont_id: str = "snes", conditioning_type: str = "audio"):
        soundfont_id = normalize_soundfont_id(soundfont_id)
        if torch is None or not _AUDIOCRAFT_AVAILABLE:
            raise RuntimeError(
                "audiocraft not installed. Install with: pip install audiocraft"
            )
        
        self.soundfont_id = soundfont_id
        self.conditioning_type = conditioning_type
        self.model = None
        self.checkpoint_loaded = False
        self.checkpoint_path: Optional[Path] = None
        self.fallback_to_base = False
        self.checkpoint_warning: Optional[str] = None
        self.config = get_model_config(conditioning_type)
        self.model_name = self.config["model_name"]
        self.device = self.config["device"]
    
    def load_model(self):
        """Load the base MusicGen model and apply fine-tuned checkpoint for the soundfont."""
        if self.model is not None:
            if self.checkpoint_warning and os.getenv("MUSICGEN_ALLOW_BASE_FALLBACK", "false").strip().lower() != "true":
                raise CheckpointIncompatibleError(self.checkpoint_warning)
            return  # Already loaded

        self.checkpoint_warning = None
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        print(f"[ML] Loading MusicGen model: {self.model_name} on {self.device}")
        print(f"[ML] Target soundfont: {self.soundfont_id.upper()}")
        
        # Load base pretrained model
        model = MusicGen.get_pretrained(self.model_name, device=self.device)
        checkpoint_loaded = False
        
        # Fine-tuned checkpoints are optional.
        checkpoint_path = get_checkpoint_path(self.soundfont_id)
        if checkpoint_path and checkpoint_path.exists():
            print(f"[ML] Loading checkpoint from {checkpoint_path}")
            raw = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(raw, dict) and "model_state_dict" in raw:
                state_dict = raw["model_state_dict"]
                epoch_info = f" (epoch {raw.get('epoch', '?')}, val_loss {raw.get('val_loss', '?'):.4f})" \
                    if "val_loss" in raw else f" (epoch {raw.get('epoch', '?')})"
                print(f"[ML] Checkpoint format: training wrapper{epoch_info}")
            else:
                state_dict = raw
                print("[ML] Checkpoint format: raw state dict")

            try:
                _validate_checkpoint(state_dict, model.lm.state_dict(), self.model_name)
            except CheckpointIncompatibleError as exc:
                allow_fallback = os.getenv("MUSICGEN_ALLOW_BASE_FALLBACK", "false").strip().lower()
                if allow_fallback not in {"true", "false"}:
                    raise ValueError("MUSICGEN_ALLOW_BASE_FALLBACK must be true or false.") from exc
                if allow_fallback != "true":
                    raise
                self.checkpoint_warning = f"{exc} Fine-tuned checkpoint was not used; using the base MusicGen Melody model."
                print(f"[ML] WARNING: {self.checkpoint_warning}")
            else:
                model.lm.load_state_dict(state_dict, strict=True)
                checkpoint_loaded = True
                print(f"[ML] Checkpoint loaded: {len(state_dict)}/{len(state_dict)} keys matched "
                      f"for {self.soundfont_id.upper()} language model")
        else:
            print(f"[ML] No checkpoint for {self.soundfont_id.upper()}; using base MusicGen")
        
        model.set_generation_params(
            top_k=self.config["top_k"],
            top_p=self.config["top_p"],
            temperature=self.config["temperature"],
        )
        self.model = model
        self.checkpoint_loaded = checkpoint_loaded
        self.checkpoint_path = checkpoint_path
        self.fallback_to_base = not checkpoint_loaded
        
        print(f"[ML] Model ready for inference ({self.soundfont_id.upper()})")
    
    def generate_from_audio(
        self,
        audio_prompt_path: Path,
        output_path: Path,
        on_decoded: Optional[Callable[[], None]] = None,
    ) -> AudioGenerationResult:
        """
        Generate audio conditioned on an audio prompt (melody).
        
        Args:
            audio_prompt_path: Path to the remapped MP3 used as melody/prompt
            output_path: Path where generated audio will be saved
        
        Returns:
            Generated audio path and duration information.
        """
        if self.model is None:
            self.load_model()
        
        print(f"[ML] Generating audio conditioned on {audio_prompt_path.name}")
        
        from math import gcd
        from scipy.signal import resample_poly

        decoded_path = audio_prompt_path.with_name(audio_prompt_path.stem + "_decoded.wav")
        decode_mp3_to_wav(audio_prompt_path, decoded_path)
        try:
            audio_np, sr = sf.read(str(decoded_path), dtype="float32", always_2d=True)
        except (RuntimeError, ValueError, OSError) as exc:
            raise ConditioningDecodeError(f"Cannot read decoded remapped MP3 audio: {exc}") from exc
        if not len(audio_np) or sr <= 0:
            raise ConditioningDecodeError("Cannot decode remapped MP3: decoded audio is empty.")
        duration_s = len(audio_np) / sr
        if on_decoded:
            on_decoded()
        # soundfile returns [samples, channels] -- transpose to [channels, samples]
        melody = torch.from_numpy(audio_np.T)

        # Resample to model's expected sample rate if needed
        model_sr = self.model.sample_rate
        if sr != model_sr:
            g = gcd(int(sr), int(model_sr))
            melody_np = melody.numpy()
            melody_np = np.stack([
                resample_poly(ch, int(model_sr) // g, int(sr) // g)
                for ch in melody_np
            ])
            melody = torch.from_numpy(melody_np.astype(np.float32))
        
        # Ensure stereo or mono as expected by model
        if melody.shape[0] > 2:
            melody = melody[:2]  # Take first 2 channels
        
        # Move to device and add batch dimension if needed
        melody = melody.unsqueeze(0).to(self.device)
        
        max_duration = float(self.model.max_duration)
        extend_stride = min(18.0, max_duration * 0.9)
        strategy = "extended" if duration_s > max_duration else "standard"
        self.model.set_generation_params(
            duration=duration_s,
            extend_stride=extend_stride,
            top_k=self.config["top_k"],
            top_p=self.config["top_p"],
            temperature=self.config["temperature"],
        )

        print(f"[ML] Target duration: {duration_s:.2f}s")
        
        with torch.inference_mode():
            generated = self.model.generate_with_chroma(
                descriptions=[None],
                melody_wavs=melody,
                melody_sample_rate=model_sr,
                progress=True,
            )
        
        # Save output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # generated shape: (batch, channels, samples)
        # Save first in batch using soundfile (avoids torchcodec dependency)
        audio_tensor = generated[0].cpu()
        target_samples = int(round(duration_s * model_sr))
        current_samples = int(audio_tensor.shape[-1])
        if target_samples > 0 and current_samples != target_samples:
            if current_samples > target_samples:
                audio_tensor = audio_tensor[..., :target_samples]
            else:
                pad = target_samples - current_samples
                if pad > max(1, int(model_sr * 0.1)):
                    raise RuntimeError("MusicGen returned audio substantially shorter than the conditioning audio.")
                audio_tensor = torch.nn.functional.pad(audio_tensor, (0, pad))

        # soundfile expects [samples, channels]
        audio_out = audio_tensor.numpy().T
        sf.write(str(output_path), audio_out, model_sr)
        
        print(f"[ML] Generated audio saved to {output_path.name}")
        return AudioGenerationResult(
            path=output_path,
            conditioning_duration_seconds=duration_s,
            generated_duration_seconds=len(audio_out) / model_sr,
            generation_strategy=strategy,
            extend_stride=extend_stride,
        )

# Global instances keyed by model and conditioning type. Instances with
# soundfont-specific checkpoints also include the soundfont ID and path so fine-tuned
# styles cannot be reused across requests. Instances without checkpoints remain
# shared as base models across soundfonts.
_inference_instances: dict[tuple[str, ...], MusicGenInference] = {}


def get_inference_engine(
    soundfont_id: str = "snes",
    conditioning_type: str = "audio",
) -> MusicGenInference:
    """Get or create an inference instance for the model/conditioning pair."""
    global _inference_instances
    soundfont_id = normalize_soundfont_id(soundfont_id)
    model_name = get_model_config(conditioning_type)["model_name"]

    checkpoint_path = get_checkpoint_path(soundfont_id)
    has_soundfont_checkpoint = bool(checkpoint_path and checkpoint_path.is_file())

    if has_soundfont_checkpoint:
        key = (model_name, conditioning_type, soundfont_id, str(checkpoint_path))
    else:
        key = (model_name, conditioning_type)

    if key not in _inference_instances:
        _inference_instances[key] = MusicGenInference(soundfont_id, conditioning_type)

    engine = _inference_instances[key]
    # A base-model engine may be shared across soundfonts. Keep the engine
    # metadata aligned with every request, including requests after cache reuse.
    engine.soundfont_id = soundfont_id
    return engine

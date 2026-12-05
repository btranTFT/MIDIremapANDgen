"""ML inference module for MusicGen-based audio generation."""

import os
from contextlib import nullcontext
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
        engine for engine in tuple(_inference_instances.values())
        if getattr(engine, "soundfont_id", None) == soundfont_id
        and getattr(engine, "checkpoint_path", None) == checkpoint_path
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
    requested_autocast_dtype: str
    actual_autocast_dtype: str
    autocast_fallback_used: bool


@dataclass(frozen=True)
class DecodedAudioPrompt:
    samples: np.ndarray
    sample_rate: int
    duration_seconds: float


def decode_audio_prompt(audio_prompt_path: Path) -> DecodedAudioPrompt:
    """Decode the conditioning MP3 once and return CPU waveform data for inference."""
    decoded_path = audio_prompt_path.with_name(audio_prompt_path.stem + "_decoded.wav")
    decode_mp3_to_wav(audio_prompt_path, decoded_path)
    try:
        audio_np, sample_rate = sf.read(str(decoded_path), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError, OSError) as exc:
        raise ConditioningDecodeError(f"Cannot read decoded remapped MP3 audio: {exc}") from exc
    if not len(audio_np) or sample_rate <= 0:
        raise ConditioningDecodeError("Cannot decode remapped MP3: decoded audio is empty.")
    return DecodedAudioPrompt(
        samples=audio_np,
        sample_rate=int(sample_rate),
        duration_seconds=len(audio_np) / sample_rate,
    )


def get_extend_stride(max_duration: float) -> float:
    """Return the configured continuation stride, capped to the model's safe range."""
    try:
        configured_stride = float(os.getenv("MUSICGEN_EXTEND_STRIDE", "18"))
    except ValueError as exc:
        raise ValueError("MUSICGEN_EXTEND_STRIDE must be a positive number of seconds.") from exc
    if not np.isfinite(configured_stride) or configured_stride <= 0:
        raise ValueError("MUSICGEN_EXTEND_STRIDE must be a positive number of seconds.")
    return min(configured_stride, max_duration * 0.9)


def get_requested_autocast_dtype() -> str:
    configured = os.getenv("MUSICGEN_AUTOCAST_DTYPE", "fp16").strip().lower()
    return configured if configured in {"fp16", "bf16", "none"} else "fp16"


def _is_cuda_out_of_memory_error(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "out of memory" in message or "cuda oom" in message


def _is_bf16_cuda_kernel_error(error: RuntimeError) -> bool:
    message = str(error).lower()
    has_bf16 = "bfloat16" in message or "bf16" in message
    has_cuda_kernel_failure = any(
        marker in message
        for marker in ("cuda", "kernel", "_thnn_")
    )
    return has_bf16 and has_cuda_kernel_failure and not _is_cuda_out_of_memory_error(error)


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
        self.actual_device: Optional[str] = None

    def _verify_model_device(self, model) -> str:
        if not str(self.device).startswith("cuda"):
            return str(self.device)
        if not torch.cuda.is_available():
            raise RuntimeError(f"MusicGen is configured for {self.device}, but CUDA is unavailable.")
        try:
            model_module = getattr(model, "lm", model)
            actual_device = str(next(model_module.parameters()).device)
        except (AttributeError, StopIteration, TypeError) as exc:
            raise RuntimeError("Cannot verify the MusicGen model's CUDA device.") from exc
        if not actual_device.startswith("cuda"):
            raise RuntimeError(
                f"MusicGen was configured for {self.device}, but model weights are on {actual_device}."
            )
        requested_device = str(self.device)
        if requested_device.startswith("cuda:") and actual_device != requested_device:
            raise RuntimeError(
                f"MusicGen was configured for {requested_device}, but model weights are on {actual_device}."
            )
        return actual_device

    def _verify_cuda_tensor(self, tensor, label: str) -> None:
        if not str(self.device).startswith("cuda"):
            return
        tensor_device = getattr(tensor, "device", None)
        if tensor_device is None or not str(tensor_device).startswith("cuda"):
            raise RuntimeError(f"{label} is not on CUDA while MusicGen is configured for {self.device}.")

    def _autocast_context(self, dtype_name: str):
        if not str(self.device).startswith("cuda") or dtype_name == "none":
            return nullcontext()
        if not torch.cuda.is_available():
            raise RuntimeError(f"MusicGen is configured for {self.device}, but CUDA is unavailable.")
        dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)
    
    def load_model(self):
        """Load the base MusicGen model and apply fine-tuned checkpoint for the soundfont."""
        if self.model is not None:
            if self.checkpoint_warning and os.getenv("MUSICGEN_ALLOW_BASE_FALLBACK", "false").strip().lower() != "true":
                raise CheckpointIncompatibleError(self.checkpoint_warning)
            self.actual_device = self._verify_model_device(self.model)
            return  # Already loaded

        self.checkpoint_warning = None
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        print(f"[ML] Loading MusicGen model: {self.model_name} on {self.device}")
        print(f"[ML] Target soundfont: {self.soundfont_id.upper()}")
        
        # Load base pretrained model
        model = MusicGen.get_pretrained(self.model_name, device=self.device)
        actual_device = self._verify_model_device(model)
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
        self.actual_device = actual_device
        self.checkpoint_loaded = checkpoint_loaded
        self.checkpoint_path = checkpoint_path
        self.fallback_to_base = not checkpoint_loaded
        
        print(f"[ML] Model ready for inference ({self.soundfont_id.upper()})")
    
    def generate_from_audio(
        self,
        audio_prompt_path: Path,
        output_path: Path,
        on_decoded: Optional[Callable[[], None]] = None,
        decoded_prompt: Optional[DecodedAudioPrompt] = None,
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
        self.actual_device = self._verify_model_device(self.model)
        
        print(f"[ML] Generating audio conditioned on {audio_prompt_path.name}")
        
        from math import gcd
        from scipy.signal import resample_poly

        if decoded_prompt is None:
            decoded_prompt = decode_audio_prompt(audio_prompt_path)
        audio_np = decoded_prompt.samples
        sr = decoded_prompt.sample_rate
        duration_s = decoded_prompt.duration_seconds

        # Resample to model's expected sample rate if needed
        model_sr = self.model.sample_rate
        if sr != model_sr:
            g = gcd(int(sr), int(model_sr))
            channels_first = audio_np.T
            melody_np = np.stack([
                resample_poly(channel, int(model_sr) // g, int(sr) // g)
                for channel in channels_first
            ])
        else:
            melody_np = audio_np.T
        
        # Ensure stereo or mono as expected by model
        if melody_np.shape[0] > 2:
            melody_np = melody_np[:2]
        
        # Prepare on CPU, then transfer the conditioning waveform to the model once.
        melody = torch.from_numpy(np.ascontiguousarray(melody_np, dtype=np.float32))
        melody = melody.unsqueeze(0).to(self.device)
        self._verify_cuda_tensor(melody, "Conditioning waveform")
        if on_decoded:
            on_decoded()
        
        max_duration = float(self.model.max_duration)
        extend_stride = get_extend_stride(max_duration)
        strategy = "extended" if duration_s > max_duration else "standard"
        self.model.set_generation_params(
            duration=duration_s,
            extend_stride=extend_stride,
            top_k=self.config["top_k"],
            top_p=self.config["top_p"],
            temperature=self.config["temperature"],
        )

        print(f"[ML] Target duration: {duration_s:.2f}s")
        
        requested_autocast_dtype = get_requested_autocast_dtype()
        is_cuda = str(self.device).startswith("cuda")
        actual_autocast_dtype = requested_autocast_dtype if is_cuda else "none"
        autocast_fallback_used = False

        def generate_with_dtype(dtype_name: str):
            with torch.inference_mode(), self._autocast_context(dtype_name):
                return self.model.generate_with_chroma(
                    descriptions=[None],
                    melody_wavs=melody,
                    melody_sample_rate=model_sr,
                    progress=True,
                )

        try:
            generated = generate_with_dtype(actual_autocast_dtype)
        except RuntimeError as exc:
            if not (
                is_cuda
                and requested_autocast_dtype == "bf16"
                and _is_bf16_cuda_kernel_error(exc)
            ):
                raise
            release_cuda_cache(self.device)
            actual_autocast_dtype = "fp16"
            autocast_fallback_used = True
            generated = generate_with_dtype(actual_autocast_dtype)

        self.requested_autocast_dtype = requested_autocast_dtype
        self.actual_autocast_dtype = actual_autocast_dtype
        self.autocast_fallback_used = autocast_fallback_used
        
        # Save output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # generated shape: (batch, channels, samples)
        # Save first in batch using soundfile (avoids torchcodec dependency)
        audio_tensor = generated[0]
        self._verify_cuda_tensor(audio_tensor, "MusicGen output")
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

        float32 = getattr(torch, "float32", None)
        if float32 is not None and getattr(audio_tensor, "dtype", float32) != float32:
            audio_tensor = audio_tensor.float()
        audio_tensor = audio_tensor.cpu()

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
            requested_autocast_dtype=requested_autocast_dtype,
            actual_autocast_dtype=actual_autocast_dtype,
            autocast_fallback_used=autocast_fallback_used,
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
    model_config = get_model_config(conditioning_type)
    model_name = model_config["model_name"]
    device = model_config.get("device", "cpu")

    checkpoint_path = get_checkpoint_path(soundfont_id)
    has_soundfont_checkpoint = bool(checkpoint_path and checkpoint_path.is_file())

    if has_soundfont_checkpoint:
        key = (model_name, conditioning_type, device, soundfont_id, str(checkpoint_path))
    else:
        key = (model_name, conditioning_type, device)

    if key not in _inference_instances:
        _inference_instances[key] = MusicGenInference(soundfont_id, conditioning_type)

    engine = _inference_instances[key]
    # A base-model engine may be shared across soundfonts. Keep the engine
    # metadata aligned with every request, including requests after cache reuse.
    engine.soundfont_id = soundfont_id
    return engine

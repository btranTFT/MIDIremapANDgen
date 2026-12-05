"""Tests for MusicGen Melody model selection and caching."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import src.ml_inference as ml_inference
from src.ml_inference import get_model_config


def _reset_engine_cache():
    ml_inference._inference_instances.clear()


def test_checkpoint_specific_engines_are_isolated_by_soundfont(monkeypatch, tmp_path):
    checkpoints = {
        soundfont: tmp_path / f"best_model_{soundfont}.pt"
        for soundfont in ("snes", "gba")
    }
    for checkpoint in checkpoints.values():
        checkpoint.touch()

    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda soundfont: checkpoints.get(soundfont))
    monkeypatch.setattr(ml_inference, "MusicGenInference", lambda soundfont, conditioning: _FakeEngine(soundfont, conditioning))
    _reset_engine_cache()

    snes_engine = ml_inference.get_inference_engine("snes", "audio")
    gba_engine = ml_inference.get_inference_engine("gba", "audio")

    assert snes_engine is not gba_engine
    assert snes_engine.soundfont_id == "snes"
    assert gba_engine.soundfont_id == "gba"


def test_changing_checkpoint_path_creates_new_engine(monkeypatch, tmp_path):
    paths = [tmp_path / "first.pt", tmp_path / "second.pt"]
    for path in paths:
        path.touch()
    selected = [paths[0]]
    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda soundfont: selected[0])
    monkeypatch.setattr(ml_inference, "MusicGenInference", lambda soundfont, conditioning: _FakeEngine(soundfont, conditioning))
    monkeypatch.setattr(ml_inference, "_inference_instances", {})

    first = ml_inference.get_inference_engine("nds")
    selected[0] = paths[1]
    second = ml_inference.get_inference_engine("nds")

    assert first is not second


def test_changing_execution_device_creates_new_engine(monkeypatch):
    device = ["cpu"]
    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda soundfont: None)
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {
        "model_name": "mock/melody", "device": device[0],
    })
    monkeypatch.setattr(ml_inference, "MusicGenInference", lambda soundfont, conditioning: _FakeEngine(soundfont, conditioning))
    monkeypatch.setattr(ml_inference, "_inference_instances", {})

    cpu_engine = ml_inference.get_inference_engine("nds")
    device[0] = "cuda:0"
    cuda_engine = ml_inference.get_inference_engine("nds")

    assert cpu_engine is not cuda_engine


def test_base_model_engine_is_shared_when_no_checkpoint_exists(monkeypatch):
    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda soundfont: None)
    monkeypatch.setattr(ml_inference, "MusicGenInference", lambda soundfont, conditioning: _FakeEngine(soundfont, conditioning))
    _reset_engine_cache()

    snes_engine = ml_inference.get_inference_engine("snes", "audio")
    gba_engine = ml_inference.get_inference_engine("gba", "audio")

    assert gba_engine is snes_engine
    assert gba_engine.soundfont_id == "gba"


class _FakeEngine:
    def __init__(self, soundfont_id: str, conditioning_type: str):
        self.soundfont_id = soundfont_id
        self.conditioning_type = conditioning_type


def _cuda_generation_engine(monkeypatch, tmp_path, generate_handler):
    autocast_dtypes = []
    generation_calls = []
    cache_clears = []

    class Tensor:
        def __init__(self, value, device="cpu", dtype="float32"):
            self.value = np.asarray(value)
            self.shape = self.value.shape
            self.device = device
            self.dtype = dtype

        def unsqueeze(self, axis):
            return Tensor(np.expand_dims(self.value, axis), self.device, self.dtype)

        def to(self, device):
            return Tensor(self.value, device, self.dtype)

        def cpu(self):
            return Tensor(self.value, "cpu", self.dtype)

        def numpy(self):
            return self.value

        def __getitem__(self, key):
            return Tensor(self.value[key], self.device, self.dtype)

    class MelodyModel:
        sample_rate = 4
        max_duration = 30
        lm = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cuda:0")]))

        def set_generation_params(self, **kwargs):
            assert kwargs["duration"] == 12

        def generate_with_chroma(self, **kwargs):
            generation_calls.append(kwargs)
            return generate_handler(len(generation_calls), kwargs, Tensor)

    def autocast(device_type, dtype):
        autocast_dtypes.append(dtype)
        return nullcontext()

    fake_torch = SimpleNamespace(
        from_numpy=Tensor,
        inference_mode=nullcontext,
        autocast=autocast,
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        nn=SimpleNamespace(functional=SimpleNamespace(
            pad=lambda tensor, padding: Tensor(
                np.pad(tensor.value, ((0, 0), (0, padding[1]))), tensor.device, tensor.dtype
            ),
        )),
    )
    monkeypatch.setattr(ml_inference, "torch", fake_torch)
    monkeypatch.setattr(ml_inference, "release_cuda_cache", lambda device: cache_clears.append(device))
    monkeypatch.setattr(ml_inference.sf, "write", lambda *args: None)
    engine = object.__new__(ml_inference.MusicGenInference)
    engine.soundfont_id = "nds"
    engine.device = "cuda:0"
    engine.actual_device = None
    engine.model = MelodyModel()
    engine.config = {"top_k": 250, "top_p": 0.0, "temperature": 1.0}
    decoded_prompt = ml_inference.DecodedAudioPrompt(np.zeros((48, 1), dtype=np.float32), 4, 12.0)
    output_path = tmp_path / "generated.wav"
    return engine, decoded_prompt, output_path, autocast_dtypes, generation_calls, cache_clears


def test_default_melody_model(monkeypatch):
    monkeypatch.delenv("MUSICGEN_MELODY_MODEL_NAME", raising=False)
    monkeypatch.setenv("MUSICGEN_MODEL_NAME", "facebook/musicgen-small")
    monkeypatch.setenv("MUSICGEN_TEXT_MODEL_NAME", "facebook/musicgen-small")
    assert get_model_config()["model_name"] == "facebook/musicgen-melody"


def test_melody_model_override(monkeypatch):
    monkeypatch.setenv("MUSICGEN_MELODY_MODEL_NAME", "test/melody-model")
    assert get_model_config("audio")["model_name"] == "test/melody-model"


def test_small_model_cannot_be_selected_as_melody_override(monkeypatch):
    monkeypatch.setenv("MUSICGEN_MELODY_MODEL_NAME", "facebook/musicgen-small")
    with pytest.raises(ValueError, match="audio-conditioned"):
        get_model_config()


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, "fp16"), ("fp16", "fp16"), ("bf16", "bf16"), ("none", "none"), ("auto", "fp16")],
)
def test_autocast_setting_defaults_invalid_values_to_fp16(monkeypatch, configured, expected):
    if configured is None:
        monkeypatch.delenv("MUSICGEN_AUTOCAST_DTYPE", raising=False)
    else:
        monkeypatch.setenv("MUSICGEN_AUTOCAST_DTYPE", configured)
    assert ml_inference.get_requested_autocast_dtype() == expected


def test_other_conditioning_types_are_rejected():
    with pytest.raises(ValueError, match="audio conditioning"):
        get_model_config("text")


def test_model_loading_retries_after_failure_and_reuses_success(monkeypatch):
    calls = []

    class Model:
        def set_generation_params(self, **kwargs):
            if len(calls) == 1:
                raise RuntimeError("initialization failed")

    def get_pretrained(name, device):
        calls.append((name, device))
        return Model()

    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(ml_inference, "_AUDIOCRAFT_AVAILABLE", True)
    monkeypatch.setattr(ml_inference, "MusicGen", SimpleNamespace(get_pretrained=get_pretrained))
    monkeypatch.setattr(ml_inference, "get_checkpoint_path", lambda style: None)
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {
        "model_name": "mock", "device": "cpu", "duration": 15,
        "top_k": 250, "top_p": 0.0, "temperature": 1.0,
    })
    engine = ml_inference.MusicGenInference("snes", "audio")
    with pytest.raises(RuntimeError, match="initialization failed"):
        engine.load_model()
    assert engine.model is None
    engine.load_model()
    model = engine.model
    engine.load_model()
    assert engine.model is model
    assert len(calls) == 2


@pytest.mark.parametrize("duration", [12, 45])
def test_audio_inference_uses_chroma_only(monkeypatch, tmp_path, duration):
    expected_stride = 18.0
    if duration > 30:
        monkeypatch.setenv("MUSICGEN_EXTEND_STRIDE", "24")
        expected_stride = 24.0
    else:
        monkeypatch.delenv("MUSICGEN_EXTEND_STRIDE", raising=False)

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
            self.shape = self.value.shape

        def unsqueeze(self, axis):
            return Tensor(np.expand_dims(self.value, axis))

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

        def __getitem__(self, key):
            return Tensor(self.value[key])

    calls = []

    class MelodyModel:
        sample_rate = 4
        max_duration = 30

        def set_generation_params(self, **kwargs):
            assert kwargs["duration"] == duration
            assert kwargs["extend_stride"] == expected_stride

        def generate_with_chroma(self, **kwargs):
            calls.append(kwargs)
            return [Tensor(np.zeros((1, duration * self.sample_rate + 4)))]

        def generate(self, **kwargs):
            pytest.fail("Unconditioned generation must not be called")

    output = tmp_path / "output.wav"
    written = []
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(
        from_numpy=Tensor, inference_mode=nullcontext,
    ))
    monkeypatch.setattr(ml_inference.sf, "read", lambda *args, **kwargs: (np.zeros((duration * 4, 1)), 4))
    monkeypatch.setattr(ml_inference.sf, "write", lambda path, audio, rate: written.append((path, audio.shape, rate)))
    decoded = []
    monkeypatch.setattr(ml_inference, "decode_mp3_to_wav", lambda source, target: decoded.append((source, target)))
    engine = object.__new__(ml_inference.MusicGenInference)
    engine.soundfont_id = "nds"
    engine.device = "cpu"
    engine.model = MelodyModel()
    engine.config = {"duration": 15, "top_k": 250, "top_p": 0.0, "temperature": 1.0}

    result = engine.generate_from_audio(tmp_path / "prompt.mp3", output)
    assert result.path == output
    assert result.conditioning_duration_seconds == duration
    assert result.generated_duration_seconds == duration
    assert result.generation_strategy == ("extended" if duration > 30 else "standard")
    assert result.extend_stride == expected_stride
    assert decoded == [(tmp_path / "prompt.mp3", tmp_path / "prompt_decoded.wav")]
    assert len(calls) == 1
    assert calls[0]["melody_wavs"].shape == (1, 1, duration * 4)
    assert calls[0]["melody_sample_rate"] == 4
    assert calls[0]["descriptions"] == [None]
    assert written == [(str(output), (duration * 4, 1), 4)]


def test_cuda_inference_uses_autocast_and_only_transfers_waveforms_once(monkeypatch, tmp_path):
    monkeypatch.delenv("MUSICGEN_AUTOCAST_DTYPE", raising=False)
    transfers = []
    output_cpu_transfers = []
    contexts = []
    autocast_calls = []

    class Tensor:
        def __init__(self, value, device="cpu", dtype="float32"):
            self.value = np.asarray(value)
            self.shape = self.value.shape
            self.device = device
            self.dtype = dtype

        def unsqueeze(self, axis):
            return Tensor(np.expand_dims(self.value, axis), self.device, self.dtype)

        def to(self, device):
            transfers.append(device)
            return Tensor(self.value, device, self.dtype)

        def cpu(self):
            output_cpu_transfers.append(self.device)
            return Tensor(self.value, "cpu", self.dtype)

        def numpy(self):
            return self.value

        def __getitem__(self, key):
            return Tensor(self.value[key], self.device, self.dtype)

    class MelodyModel:
        sample_rate = 4
        max_duration = 30
        lm = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cuda:0")]))

        def set_generation_params(self, **kwargs):
            assert kwargs["duration"] == 12

        def generate_with_chroma(self, **kwargs):
            assert kwargs["melody_wavs"].device == "cuda:0"
            return [Tensor(np.zeros((1, 48)), "cuda:0")]

    def inference_mode():
        contexts.append("inference")
        return nullcontext()

    def autocast(device_type, dtype):
        autocast_calls.append((device_type, dtype))
        return nullcontext()

    fake_torch = SimpleNamespace(
        from_numpy=Tensor,
        inference_mode=inference_mode,
        autocast=autocast,
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        nn=SimpleNamespace(functional=SimpleNamespace(
            pad=lambda tensor, padding: Tensor(np.pad(tensor.value, ((0, 0), (0, padding[1]))), tensor.device, tensor.dtype),
        )),
    )
    monkeypatch.setattr(ml_inference, "torch", fake_torch)
    monkeypatch.setattr(ml_inference.sf, "write", lambda *args: None)
    monkeypatch.delenv("MUSICGEN_EXTEND_STRIDE", raising=False)
    engine = object.__new__(ml_inference.MusicGenInference)
    engine.soundfont_id = "nds"
    engine.device = "cuda:0"
    engine.actual_device = None
    engine.model = MelodyModel()
    engine.config = {"top_k": 250, "top_p": 0.0, "temperature": 1.0}

    result = engine.generate_from_audio(
        tmp_path / "prompt.mp3",
        tmp_path / "generated.wav",
        decoded_prompt=ml_inference.DecodedAudioPrompt(np.zeros((48, 1), dtype=np.float32), 4, 12.0),
    )

    assert result.generated_duration_seconds == 12
    assert transfers == ["cuda:0"]
    assert output_cpu_transfers == ["cuda:0"]
    assert contexts == ["inference"]
    assert autocast_calls == [("cuda", "float16")]
    assert result.requested_autocast_dtype == "fp16"
    assert result.actual_autocast_dtype == "fp16"
    assert result.autocast_fallback_used is False


def test_cuda_guards_reject_cpu_model_or_waveform(monkeypatch):
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
    ))
    engine = object.__new__(ml_inference.MusicGenInference)
    engine.device = "cuda:0"
    cpu_model = SimpleNamespace(lm=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")])))

    with pytest.raises(RuntimeError, match="model weights are on cpu"):
        engine._verify_model_device(cpu_model)
    with pytest.raises(RuntimeError, match="is not on CUDA"):
        engine._verify_cuda_tensor(SimpleNamespace(device="cpu"), "MusicGen output")


def test_explicit_bf16_kernel_failure_retries_once_with_fp16(monkeypatch, tmp_path):
    def generate_handler(call_number, kwargs, tensor_type):
        if call_number == 1:
            raise RuntimeError("_thnn_fused_lstm_cell_cuda not implemented for 'BFloat16'")
        return [tensor_type(np.zeros((1, 48)), "cuda:0")]

    monkeypatch.setenv("MUSICGEN_AUTOCAST_DTYPE", "bf16")
    engine, decoded_prompt, output_path, autocast_dtypes, calls, cache_clears = _cuda_generation_engine(
        monkeypatch, tmp_path, generate_handler
    )

    result = engine.generate_from_audio(
        tmp_path / "prompt.mp3", output_path, decoded_prompt=decoded_prompt
    )

    assert len(calls) == 2
    assert autocast_dtypes == ["bfloat16", "float16"]
    assert cache_clears == ["cuda:0"]
    assert result.requested_autocast_dtype == "bf16"
    assert result.actual_autocast_dtype == "fp16"
    assert result.autocast_fallback_used is True


@pytest.mark.parametrize(
    "error_message",
    [
        "unrelated MusicGen runtime failure",
        "BFloat16 is unsupported by this CPU operator",
        "CUDA out of memory while allocating a BFloat16 tensor",
    ],
)
def test_explicit_bf16_does_not_retry_unrelated_or_oom_errors(monkeypatch, tmp_path, error_message):
    def generate_handler(call_number, kwargs, tensor_type):
        raise RuntimeError(error_message)

    monkeypatch.setenv("MUSICGEN_AUTOCAST_DTYPE", "bf16")
    engine, decoded_prompt, output_path, autocast_dtypes, calls, cache_clears = _cuda_generation_engine(
        monkeypatch, tmp_path, generate_handler
    )

    with pytest.raises(RuntimeError) as raised:
        engine.generate_from_audio(
            tmp_path / "prompt.mp3", output_path, decoded_prompt=decoded_prompt
        )

    assert str(raised.value) == error_message
    assert len(calls) == 1
    assert autocast_dtypes == ["bfloat16"]
    assert cache_clears == []


def test_full_length_generated_wav_matches_decoded_conditioning(monkeypatch, tmp_path):
    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
            self.shape = self.value.shape

        def unsqueeze(self, axis):
            return Tensor(np.expand_dims(self.value, axis))

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

        def __getitem__(self, key):
            return Tensor(self.value[key])

    calls = {}

    class MelodyModel:
        sample_rate = 8000
        max_duration = 30

        def set_generation_params(self, **kwargs):
            calls["params"] = kwargs

        def generate_with_chroma(self, **kwargs):
            calls["chroma"] = kwargs
            return [Tensor(np.zeros((1, 45 * self.sample_rate + 10), dtype=np.float32))]

    def decode(source, target):
        ml_inference.sf.write(str(target), np.zeros(45 * 8000, dtype=np.float32), 8000)

    monkeypatch.setattr(ml_inference, "decode_mp3_to_wav", decode)
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(from_numpy=Tensor, inference_mode=nullcontext))
    engine = object.__new__(ml_inference.MusicGenInference)
    engine.soundfont_id = "nds"
    engine.device = "cpu"
    engine.model = MelodyModel()
    engine.config = {"top_k": 250, "top_p": 0.0, "temperature": 1.0}
    result = engine.generate_from_audio(tmp_path / "remapped.mp3", tmp_path / "generated.wav")

    assert calls["params"]["duration"] == 45
    assert calls["params"]["extend_stride"] == 18
    assert calls["chroma"]["descriptions"] == [None]
    assert calls["chroma"]["melody_wavs"].shape == (1, 1, 45 * 8000)
    assert result.generation_strategy == "extended"
    assert ml_inference.sf.info(str(result.path)).duration == 45
    assert result.generated_duration_seconds == result.conditioning_duration_seconds == 45


def test_cuda_diagnostics_tolerate_unavailable_memory_stats(monkeypatch):
    def unavailable(device):
        raise RuntimeError("memory stats unavailable")

    def empty_cache():
        raise RuntimeError("cache unavailable")

    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda device: "Mock GPU",
                           memory_allocated=unavailable, empty_cache=empty_cache)
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(cuda=cuda))
    diagnostics = ml_inference.get_device_diagnostics("cuda:0")
    assert diagnostics == {
        "selected_device": "cuda:0", "cuda_available": True,
        "gpu_name": "Mock GPU", "allocated_memory_bytes": None,
    }
    ml_inference.release_cuda_cache("cuda:0")

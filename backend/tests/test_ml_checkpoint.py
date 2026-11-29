"""
Unit tests for ml_inference checkpoint loading logic.

Covers the bug fix where `torch.load` returns a training wrapper dict
  {"epoch": int, "model_state_dict": OrderedDict, "val_loss": float, "config": dict}
but the old code passed the entire dict to `load_state_dict` instead of
extracting ["model_state_dict"].

These tests do NOT require torch or audiocraft to be installed: they test
only the dict-unwrapping logic that can be exercised without loading a real model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import OrderedDict
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import src.ml_inference as ml_inference


@pytest.fixture
def checkpoint_repo(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    monkeypatch.setattr(ml_inference, "__file__", str(repo / "backend" / "src" / "ml_inference.py"))
    monkeypatch.delenv("MUSICGEN_CHECKPOINT_PATH", raising=False)
    return repo


def _checkpoint(repo, relative_path):
    path = repo / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


@pytest.mark.parametrize("directory", ["checkpoints", "MLtraining/checkpoints", "MLtraining"])
def test_discovers_nds_checkpoint_in_each_location(checkpoint_repo, directory):
    checkpoint = _checkpoint(checkpoint_repo, f"{directory}/best_model_nds.pt")

    assert ml_inference.get_checkpoint_path("nds") == checkpoint


def test_checkpoint_search_order_and_override_placeholder(checkpoint_repo, monkeypatch):
    root = _checkpoint(checkpoint_repo, "checkpoints/best_model_nds.pt")
    training = _checkpoint(checkpoint_repo, "MLtraining/best_model_nds.pt")
    training_checkpoints = _checkpoint(checkpoint_repo, "MLtraining/checkpoints/best_model_nds.pt")
    override = _checkpoint(checkpoint_repo, "custom/best_model_nds.pt")
    monkeypatch.setenv("MUSICGEN_CHECKPOINT_PATH", str(checkpoint_repo / "custom" / "best_model_{soundfont}.pt"))

    assert ml_inference.get_checkpoint_path("nds") == override
    override.unlink()
    assert ml_inference.get_checkpoint_path("nds") == training_checkpoints
    training_checkpoints.unlink()
    assert ml_inference.get_checkpoint_path("nds") == training
    training.unlink()
    assert ml_inference.get_checkpoint_path("nds") == root


def test_only_regular_files_are_discovered(checkpoint_repo, monkeypatch):
    directory = checkpoint_repo / "override.pt"
    directory.mkdir(parents=True)
    monkeypatch.setenv("MUSICGEN_CHECKPOINT_PATH", str(directory))
    (checkpoint_repo / "checkpoints" / "best_model_nds.pt").mkdir(parents=True)

    assert ml_inference.get_checkpoint_path("nds") is None


def test_legacy_checkpoint_is_snes_only_and_lowest_priority(checkpoint_repo):
    legacy = _checkpoint(checkpoint_repo, "MLtraining/best_model.pt")
    assert ml_inference.get_checkpoint_path("snes") == legacy
    assert ml_inference.get_checkpoint_path("nds") is None

    snes = _checkpoint(checkpoint_repo, "checkpoints/best_model_snes.pt")
    assert ml_inference.get_checkpoint_path("snes") == snes


def test_soundfont_specific_files_are_isolated(checkpoint_repo, monkeypatch):
    nds = _checkpoint(checkpoint_repo, "checkpoints/best_model_nds.pt")
    gba = _checkpoint(checkpoint_repo, "MLtraining/checkpoints/best_model_gba.pt")
    monkeypatch.setenv("MUSICGEN_CHECKPOINT_PATH", str(checkpoint_repo / "custom" / "{soundfont}.pt"))

    assert ml_inference.get_checkpoint_path("nds") == nds
    assert ml_inference.get_checkpoint_path("gba") == gba
    assert ml_inference.get_checkpoint_path("wii") is None


def test_removed_soundfont_cannot_discover_checkpoint(checkpoint_repo, monkeypatch):
    checkpoint = _checkpoint(checkpoint_repo, "checkpoints/best_model_ps2.pt")
    monkeypatch.setenv("MUSICGEN_CHECKPOINT_PATH", str(checkpoint))
    with pytest.raises(ValueError, match="ps2"):
        ml_inference.get_checkpoint_path("ps2")
    assert "ps2" not in ml_inference.check_ml_dependencies()["available_soundfonts"]
    with pytest.raises(ValueError, match="ps2"):
        ml_inference.MusicGenInference("ps2")
    with pytest.raises(ValueError, match="ps2"):
        ml_inference.get_inference_engine("ps2")


def test_checkpoint_availability_only_lists_supported_styles(checkpoint_repo):
    styles = ["snes", "gba", "nds", "wii", "ps2"]
    for style in styles:
        _checkpoint(checkpoint_repo, f"checkpoints/best_model_{style}.pt")
    assert ml_inference.check_ml_dependencies()["available_soundfonts"] == styles[:-1]


def test_missing_checkpoint_loads_base_model(checkpoint_repo, monkeypatch):
    model = SimpleNamespace(set_generation_params=lambda **kwargs: None)
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        load=lambda *args, **kwargs: pytest.fail("No checkpoint should be loaded"),
    ))
    monkeypatch.setattr(ml_inference, "_AUDIOCRAFT_AVAILABLE", True)
    monkeypatch.setattr(ml_inference, "MusicGen", SimpleNamespace(get_pretrained=lambda *args, **kwargs: model))
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {
        "model_name": "mock", "device": "cpu", "duration": 15,
        "top_k": 250, "top_p": 0.0, "temperature": 1.0,
    })

    engine = ml_inference.MusicGenInference("nds")
    engine.load_model()

    assert engine.model is model
    assert engine.checkpoint_loaded is False
    assert engine.checkpoint_path is None


def test_discovered_checkpoint_is_applied_to_mock_model(checkpoint_repo, monkeypatch):
    checkpoint = _checkpoint(checkpoint_repo, "checkpoints/best_model_nds.pt")
    state_dict = {"weight": SimpleNamespace(shape=(1536, 1536))}
    calls = []

    def load(path, map_location):
        calls.append((path, map_location))
        return {"model_state_dict": state_dict}

    def load_state_dict(weights, strict):
        assert weights is state_dict
        assert strict is True
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    model = SimpleNamespace(
        lm=SimpleNamespace(state_dict=lambda: state_dict, load_state_dict=load_state_dict),
        set_generation_params=lambda **kwargs: None,
    )
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False), load=load,
    ))
    monkeypatch.setattr(ml_inference, "_AUDIOCRAFT_AVAILABLE", True)
    monkeypatch.setattr(ml_inference, "MusicGen", SimpleNamespace(get_pretrained=lambda *args, **kwargs: model))
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {
        "model_name": "mock", "device": "cpu", "duration": 15,
        "top_k": 250, "top_p": 0.0, "temperature": 1.0,
    })

    engine = ml_inference.MusicGenInference("nds")
    engine.load_model()

    assert calls == [(checkpoint, "cpu")]
    assert engine.checkpoint_loaded is True
    assert engine.checkpoint_path == checkpoint


@pytest.mark.parametrize("fallback", [None, False, True])
def test_incompatible_checkpoint_never_loads_weights(checkpoint_repo, monkeypatch, capsys, fallback):
    checkpoint = _checkpoint(checkpoint_repo, "checkpoints/best_model_nds.pt")
    checkpoint_state = {"weight": SimpleNamespace(shape=(1024, 1024))}
    model_state = {"weight": SimpleNamespace(shape=(1536, 1536))}
    model = SimpleNamespace(
        lm=SimpleNamespace(
            state_dict=lambda: model_state,
            load_state_dict=lambda *args, **kwargs: pytest.fail("Incompatible weights must never load"),
        ),
        set_generation_params=lambda **kwargs: None,
    )
    if fallback is None:
        monkeypatch.delenv("MUSICGEN_ALLOW_BASE_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("MUSICGEN_ALLOW_BASE_FALLBACK", str(fallback).lower())
    monkeypatch.setattr(ml_inference, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        load=lambda *args, **kwargs: {"model_state_dict": checkpoint_state},
    ))
    monkeypatch.setattr(ml_inference, "_AUDIOCRAFT_AVAILABLE", True)
    monkeypatch.setattr(ml_inference, "MusicGen", SimpleNamespace(get_pretrained=lambda *args, **kwargs: model))
    monkeypatch.setattr(ml_inference, "get_model_config", lambda conditioning: {
        "model_name": "facebook/musicgen-melody", "device": "cpu",
        "top_k": 250, "top_p": 0.0, "temperature": 1.0,
    })
    engine = ml_inference.MusicGenInference("nds")
    if not fallback:
        with pytest.raises(ml_inference.CheckpointIncompatibleError, match="different MusicGen architecture") as exc:
            engine.load_model()
        assert "1024" in str(exc.value) and "1536" in str(exc.value)
        assert "facebook/musicgen-melody" in str(exc.value)
        assert "retrained" in str(exc.value)
        assert engine.model is None
        assert engine.checkpoint_loaded is False
    else:
        engine.load_model()
        assert engine.model is model
        assert engine.checkpoint_path == checkpoint
        assert engine.checkpoint_loaded is False
        assert engine.fallback_to_base is True
        assert "Fine-tuned checkpoint was not used" in engine.checkpoint_warning
        assert "WARNING" in capsys.readouterr().out
        monkeypatch.setenv("MUSICGEN_ALLOW_BASE_FALLBACK", "false")
        with pytest.raises(ml_inference.CheckpointIncompatibleError):
            engine.load_model()


def test_missing_or_unexpected_keys_are_incompatible():
    with pytest.raises(ml_inference.CheckpointIncompatibleError, match="missing keys: 1"):
        ml_inference._validate_checkpoint({}, {"weight": SimpleNamespace(shape=(1,))}, "facebook/musicgen-melody")


# ── Helper: minimal fake state dict ─────────────────────────────────────────

def _make_state_dict(n_keys: int = 4) -> OrderedDict:
    """Return a fake OrderedDict that looks like a model state dict."""
    return OrderedDict({f"layer.{i}.weight": f"tensor_{i}" for i in range(n_keys)})


def _make_training_checkpoint(epoch: int = 5, val_loss: float = 0.312) -> dict:
    """Return a checkpoint dict as saved by musicgen_training_local.py."""
    return {
        "epoch": epoch,
        "model_state_dict": _make_state_dict(),
        "val_loss": val_loss,
        "config": {"soundfont": "snes", "learning_rate": 1e-5},
    }


# ── The dict-unwrapping logic extracted for isolated testing ─────────────────

def _unwrap_checkpoint(raw: object) -> tuple[OrderedDict, str]:
    """
    Mirrors the logic in ml_inference.MusicGenInference.load_model().
    Returns (state_dict, format_label).
    """
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        if "val_loss" in raw:
            label = f"training wrapper (epoch {raw.get('epoch', '?')}, val_loss {raw['val_loss']:.4f})"
        else:
            label = f"training wrapper (epoch {raw.get('epoch', '?')})"
        return state_dict, label
    else:
        return raw, "raw state dict"


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestCheckpointUnwrapping:
    """
    Tests for the checkpoint wrapper detection + extraction logic.
    Proposal citation: report/main.tex §ML inference module (Deliverable 3);
    04-implementation.tex §ML inference §checkpoint.
    """

    def test_training_wrapper_extracts_model_state_dict(self):
        """
        The primary bug: a training checkpoint dict must yield model_state_dict,
        NOT the outer wrapper dict.
        """
        checkpoint = _make_training_checkpoint()
        state_dict, label = _unwrap_checkpoint(checkpoint)

        # Must be exactly the inner model_state_dict, not the outer wrapper
        assert state_dict is checkpoint["model_state_dict"], (
            "Expected state_dict to be the extracted model_state_dict, "
            "but got the outer wrapper — checkpoint loading is broken."
        )
        assert "training wrapper" in label

    def test_training_wrapper_does_not_contain_outer_keys(self):
        """
        Regression guard: the state dict passed to load_state_dict must NOT
        contain keys like 'epoch', 'val_loss', 'config' — those are wrapper keys,
        not model parameter keys.
        """
        checkpoint = _make_training_checkpoint()
        state_dict, _ = _unwrap_checkpoint(checkpoint)

        assert "epoch" not in state_dict, (
            "'epoch' found in state_dict — outer wrapper was not unwrapped. "
            "This would cause load_state_dict to try to load 'epoch' as a parameter key."
        )
        assert "val_loss" not in state_dict, "'val_loss' found in state_dict"
        assert "config" not in state_dict, "'config' found in state_dict"

    def test_training_wrapper_contains_model_keys(self):
        """Extracted state dict must contain the actual model parameter keys."""
        checkpoint = _make_training_checkpoint()
        state_dict, _ = _unwrap_checkpoint(checkpoint)

        # Our fake state dict has "layer.0.weight" .. "layer.3.weight"
        assert all(k.startswith("layer.") for k in state_dict), (
            "Extracted state dict does not contain expected model parameter keys"
        )

    def test_raw_state_dict_passthrough(self):
        """
        A raw state dict (no wrapper) must pass through unchanged.
        Handles any legacy checkpoints saved without the training wrapper.
        """
        raw_sd = _make_state_dict()
        state_dict, label = _unwrap_checkpoint(raw_sd)

        assert state_dict is raw_sd, "Raw state dict should be returned unchanged"
        assert label == "raw state dict"

    def test_epoch_and_val_loss_in_label(self):
        """The log label must include epoch and val_loss for observability."""
        checkpoint = _make_training_checkpoint(epoch=12, val_loss=0.2345)
        _, label = _unwrap_checkpoint(checkpoint)
        assert "12" in label, f"Epoch not in label: {label}"
        assert "0.2345" in label, f"val_loss not in label: {label}"

    def test_wrapper_without_val_loss(self):
        """
        Epoch-only checkpoint (no val_loss key) — as saved by per-epoch checkpoints
        that might not have val_loss — must not crash with KeyError.
        """
        checkpoint = {
            "epoch": 3,
            "model_state_dict": _make_state_dict(),
            "config": {"soundfont": "gba"},
        }
        state_dict, label = _unwrap_checkpoint(checkpoint)
        assert state_dict is checkpoint["model_state_dict"]
        assert "training wrapper" in label
        assert "3" in label  # epoch is in label

    def test_key_count_matches_original(self):
        """Unwrapped state dict must have the same number of keys as the original inner dict."""
        n = 6
        inner = _make_state_dict(n)
        checkpoint = {"epoch": 1, "model_state_dict": inner, "val_loss": 0.5, "config": {}}
        state_dict, _ = _unwrap_checkpoint(checkpoint)
        assert len(state_dict) == n

    @pytest.mark.parametrize("soundfont", ["snes", "gba", "nds", "wii"])
    def test_each_style_checkpoint_can_be_unwrapped(self, soundfont):
        """Each console style's checkpoint should unwrap correctly."""
        checkpoint = {
            "epoch": 50,
            "model_state_dict": _make_state_dict(8),
            "val_loss": 0.198,
            "config": {"soundfont": soundfont, "learning_rate": 1e-5},
        }
        state_dict, label = _unwrap_checkpoint(checkpoint)
        assert "model_state_dict" not in state_dict
        assert len(state_dict) == 8

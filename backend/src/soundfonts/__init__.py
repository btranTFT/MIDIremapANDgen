"""Soundfont registry."""

from pathlib import Path

from . import snes, gba, nds, wii

_REGISTRY = [
    ("snes", snes.PATH),
    ("gba", gba.PATH),
    ("nds", nds.PATH),
    ("wii", wii.PATH),
]

VALID_IDS = {sid for sid, _ in _REGISTRY}


def normalize_soundfont_id(soundfont_id: str) -> str:
    soundfont_id = (soundfont_id or "").strip().lower()
    if soundfont_id not in VALID_IDS:
        raise ValueError(f"Invalid soundfont id: {soundfont_id!r}. Valid: {', '.join(sorted(VALID_IDS))}")
    return soundfont_id


def get_soundfont_path(soundfont_id: str) -> Path:
    soundfont_id = normalize_soundfont_id(soundfont_id)
    for sid, path in _REGISTRY:
        if sid == soundfont_id:
            resolved = path.resolve()
            print(f"[SOUNDFONTS] get_soundfont_path({soundfont_id!r}) -> {resolved}")
            return resolved
    raise ValueError(f"Soundfont path not registered for {soundfont_id!r}")


def list_soundfonts():
    return [{"id": sid, "label": sid.upper()} for sid, _ in _REGISTRY]

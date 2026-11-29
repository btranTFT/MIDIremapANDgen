import shutil
import wave

import pytest

from src.audio_renderer import ConditioningDecodeError, convert_to_mp3, decode_mp3_to_wav


@pytest.mark.skipif(shutil.which("lame") is None, reason="LAME is not installed")
def test_lame_decodes_actual_remapped_mp3(tmp_path):
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\0\0" * 4410)
    mp3 = tmp_path / "remapped.mp3"
    decoded = tmp_path / "remapped_decoded.wav"

    convert_to_mp3(source, mp3)
    assert decode_mp3_to_wav(mp3, decoded) == decoded
    with wave.open(str(decoded), "rb") as wav:
        assert wav.getframerate() == 44100
        assert wav.getnframes() > 0


@pytest.mark.skipif(shutil.which("lame") is None, reason="LAME is not installed")
def test_invalid_mp3_reports_decode_failure(tmp_path):
    mp3 = tmp_path / "broken.mp3"
    mp3.write_bytes(b"not an mp3")
    with pytest.raises(ConditioningDecodeError, match="decode remapped MP3"):
        decode_mp3_to_wav(mp3, tmp_path / "decoded.wav")

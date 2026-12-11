import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.providers import registry
from jarvis.providers.stt_faster_whisper import resample


def test_resample_length_and_identity():
    audio = np.sin(np.linspace(0, 100, 48000)).astype(np.float32)
    assert resample(audio, 48000, 16000).shape == (16000,)
    assert resample(audio, 16000, 16000) is not None
    assert resample(np.zeros(0), 48000, 16000).size == 0


def test_unknown_provider_raises():
    s = Settings(tts_provider="nope")
    with pytest.raises(ValueError, match="Unknown TTS provider"):
        registry.create_tts(s)


def test_custom_provider_registration(monkeypatch):
    sentinel = object()
    monkeypatch.setitem(registry.STT_PROVIDERS, "fake", lambda s: sentinel)
    assert registry.create_stt(Settings(stt_provider="fake")) is sentinel


def test_piper_missing_voice_has_helpful_error(tmp_path):
    from jarvis.providers.tts_piper import PiperTTS

    with pytest.raises(FileNotFoundError, match="download_voices"):
        PiperTTS(tmp_path / "missing.onnx")

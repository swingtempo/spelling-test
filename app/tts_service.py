"""Text-to-speech.

Two back-ends:

* **Kokoro** (default) -- the bundled Kokoro-82M ONNX model. Kokoro is widely
  regarded as producing the most natural, correctly-pronounced open-source
  English speech, so it is the default and the best choice for a spelling app
  where pronunciation accuracy matters.
* **OpenAI-compatible** -- any server exposing ``POST /audio/speech`` (OpenAI,
  Groq, etc.), configured in ``config.json``.

The Kokoro model is loaded once and cached.
"""

from __future__ import annotations

import io
import threading
from typing import Optional, Tuple

import requests

from .config import config


class TTSService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kokoro = None
        self._kokoro_sig = None
        self._available: Optional[str] = None

    # -- Kokoro --------------------------------------------------------------
    def _ensure_kokoro(self, model_path: str, voices_path: str):
        import kokoro_onnx

        sig = (model_path, voices_path)
        if self._kokoro is not None and self._kokoro_sig == sig:
            return self._kokoro
        with self._lock:
            if self._kokoro is None or self._kokoro_sig != sig:
                self._kokoro = kokoro_onnx.Kokoro(model_path, voices_path)
                self._kokoro_sig = sig
        return self._kokoro

    def synthesize_kokoro(self, text: str, voice: str) -> Tuple[bytes, int]:
        cfg = config.get()
        model_path = cfg.tts.kokoro.model
        voices_path = cfg.tts.kokoro.voices
        if not voice:
            voice = cfg.tts.kokoro.voice
        model = self._ensure_kokoro(model_path, voices_path)
        audio, sample_rate = model.create(text, voice=voice, speed=0.95)
        return _to_wav(audio, sample_rate)

    # -- OpenAI-compatible ---------------------------------------------------
    def synthesize_openai(self, text: str, voice: Optional[str] = None) -> bytes:
        cfg = config.get()
        base = cfg.tts.openai.base_url.rstrip("/")
        if not base:
            raise RuntimeError("TTS provider 'openai' requires base_url")
        body = {
            "model": cfg.tts.openai.model,
            "input": text,
            "voice": voice or cfg.tts.openai.voice,
        }
        headers = {}
        if cfg.tts.openai.api_key:
            headers["Authorization"] = f"Bearer {cfg.tts.openai.api_key}"
        resp = _post_with_fallback(base, "speech", body, headers)
        if resp.status_code != 200:
            raise RuntimeError(f"TTS error {resp.status_code}: {resp.text[:300]}")
        return resp.content

    # -- public API ----------------------------------------------------------
    def synthesize(self, text: str, voice: Optional[str] = None) -> bytes:
        cfg = config.get()
        if cfg.tts.provider == "kokoro":
            return self.synthesize_kokoro(text, voice or cfg.tts.kokoro.voice)
        return self.synthesize_openai(text, voice)

    def voices(self) -> list[str]:
        cfg = config.get()
        if cfg.tts.provider != "kokoro":
            return []
        try:
            model = self._ensure_kokoro(cfg.tts.kokoro.model, cfg.tts.kokoro.voices)
            return model.get_voices()
        except Exception:
            return []


def _to_wav(audio, sample_rate: int) -> bytes:
    """Encode a float32 mono numpy array as a 16-bit WAV."""
    import numpy as np
    import wave

    audio = np.asarray(audio, dtype="float32").flatten()
    # Soft-clip and normalise to a pleasant loudness.
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio * (0.85 / peak)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _post_with_fallback(base: str, suffix: str, body, headers) -> requests.Response:
    """POST to ``{base}/{suffix}``; retry with ``/v1`` inserted on 404."""
    url = f"{base}/{suffix}"
    resp = requests.post(url, json=body, headers=headers, timeout=60)
    if resp.status_code == 404:
        base2 = base.rstrip("/")
        if "/v1" not in base2:
            resp = requests.post(f"{base2}/v1/{suffix}", json=body, headers=headers, timeout=60)
    return resp


# Module-level singleton.
tts = TTSService()

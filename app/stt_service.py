"""Speech-to-text.

Two back-ends:

* **Whisper** (default) -- the bundled ``faster-whisper`` model. Default model
  is ``medium.en`` (good speed/accuracy balance for short words); set it to
  ``large-v3-turbo`` for the most accurate results.
* **OpenAI-compatible** -- any server exposing ``POST /audio/transcriptions``.

Audio from the browser is decoded with PyAV (handles webm/opus/mp4/wav) into
a 16 kHz mono float32 array, which is passed to faster-whisper directly (this
avoids a PyAV/``decode_audio`` version quirk when reading from a file path).
"""

from __future__ import annotations

import io
import threading
from typing import Dict, Optional

import numpy as np
import requests

from .config import config


class STTService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper = None
        self._whisper_model = None

    # -- audio decoding ------------------------------------------------------
    def decode_to_16k(self, data: bytes) -> np.ndarray:
        import av

        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("No audio stream in the uploaded file")
            stream = container.streams.audio[0]
            frames = []
            for f in container.decode(audio=0):
                raw = f.to_ndarray()
                mono = raw.mean(axis=0) if raw.ndim == 2 else raw
                mono = mono.astype("float32")
                # Normalise integer sample formats to the [-1, 1] float range.
                if raw.dtype == np.int16:
                    mono = mono / 32768.0
                elif raw.dtype == np.int32:
                    mono = mono / 2147483648.0
                elif raw.dtype == np.uint8:
                    mono = (mono - 128.0) / 128.0
                # float16/32/64 are already in [-1, 1].
                frames.append(mono)
            if not frames:
                raise ValueError("Could not decode audio")
        # Concatenate the per-frame mono arrays (1-D).
        arr = np.concatenate(frames, axis=0)
        if arr.size == 0:
            raise ValueError("Decoded audio is empty")
        target = int(stream.rate)
        if target == 16000:
            return arr.astype("float32")
        # Linear resample to 16 kHz (adequate for short speech clips).
        n = int(len(arr) * 16000 / target)
        idx = np.linspace(0, len(arr) - 1, n)
        resampled = np.interp(idx, np.arange(len(arr)), arr)
        return resampled.astype("float32")

    # -- Whisper -------------------------------------------------------------
    def _ensure_whisper(self, model: str, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        if self._whisper is not None and self._whisper_model == model:
            return self._whisper
        with self._lock:
            if self._whisper is None or self._whisper_model != model:
                self._whisper = WhisperModel(model, device=device, compute_type=compute_type)
                self._whisper_model = model
        return self._whisper

    def transcribe_whisper(self, data: bytes) -> Dict:
        cfg = config.get()
        audio = self.decode_to_16k(data)
        model = self._ensure_whisper(
            cfg.stt.whisper.model, cfg.stt.whisper.device, cfg.stt.whisper.compute_type
        )
        segments, info = model.transcribe(
            audio,
            beam_size=5,
            language="en",
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return {
            "text": text,
            "language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "duration_seconds": round(float(info.duration), 2),
            "backend": "faster-whisper",
            "model": cfg.stt.whisper.model,
        }

    # -- OpenAI-compatible ---------------------------------------------------
    def transcribe_openai(self, data: bytes) -> Dict:
        cfg = config.get()
        base = cfg.stt.openai.base_url.rstrip("/")
        if not base:
            raise RuntimeError("STT provider 'openai' requires base_url")
        headers = {}
        if cfg.stt.openai.api_key:
            headers["Authorization"] = f"Bearer {cfg.stt.openai.api_key}"
        files = {
            "file": ("recording.webm", data, "audio/webm"),
            "model": cfg.stt.openai.model,
            "language": "en",
        }
        resp = _post_with_fallback_form(base, "transcriptions", files, headers)
        if resp.status_code != 200:
            raise RuntimeError(f"STT error {resp.status_code}: {resp.text[:300]}")
        try:
            payload = resp.json()
        except Exception:
            raise RuntimeError(f"STT returned non-JSON: {resp.text[:200]}")
        return {
            "text": (payload.get("text") or "").strip(),
            "language": "en",
            "language_probability": 1.0,
            "duration_seconds": None,
            "backend": "openai-compatible",
            "model": cfg.stt.openai.model,
        }

    # -- public API ----------------------------------------------------------
    def transcribe(self, data: bytes) -> Dict:
        cfg = config.get()
        if cfg.stt.provider == "whisper":
            return self.transcribe_whisper(data)
        return self.transcribe_openai(data)


def _post_with_fallback_form(base: str, suffix: str, files, headers):
    url = f"{base}/{suffix}"
    resp = requests.post(url, files=files, headers=headers, timeout=120)
    if resp.status_code == 404 and "/v1" not in base:
        resp = requests.post(f"{base.rstrip('/')}/v1/{suffix}", files=files, headers=headers, timeout=120)
    return resp


# Module-level singleton.
stt = STTService()

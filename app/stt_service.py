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
from .whisper_cpp_service import WhisperCppUnavailable, whisper_cpp


class STTService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper = None
        self._whisper_key = None
        self._resolved_device: Optional[str] = None

    @staticmethod
    def _cuda_available() -> bool:
        """True if a CUDA GPU is actually usable by CTranslate2. On AMD (or a
        CPU-only ctranslate2 install) this is False, so 'auto' safely falls
        back to CPU instead of crashing."""
        try:
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    @classmethod
    def resolve_whisper(cls, device: str, compute_type: str) -> Tuple[str, str]:
        """Resolve 'auto' to concrete values; degrade to CPU if no CUDA GPU is
        present (covers AMD, or a CPU-only ctranslate2 build).

        On CUDA we default to int8: it loads on every NVIDIA GPU (Pascal through
        Ampere), whereas float16 is faster but only on compute-capability >= 7.0
        (Turing+) GPUs and is otherwise rejected by ctranslate2."""
        if device == "auto":
            device = "cuda" if cls._cuda_available() else "cpu"
        elif device == "cuda" and not cls._cuda_available():
            print("[whisper] device='cuda' requested but no CUDA GPU detected - falling back to CPU")
            device = "cpu"
        if compute_type in ("auto", ""):
            compute_type = "int8"  # safe on CUDA (all archs) and on CPU
        return device, compute_type

    def device_in_use(self) -> Optional[str]:
        """The device Whisper is (or will be) running on, for the health UI.
        Before the model is loaded, report what's configured; after, the actual."""
        if self._resolve_provider() != "whisper":
            return None
        if self._whisper is not None:
            return self._resolved_device or config.get().stt.whisper.device
        return config.get().stt.whisper.device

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
        device, compute_type = self.resolve_whisper(device, compute_type)
        key = (model, device, compute_type)
        if self._whisper is not None and self._whisper_key == key:
            self._resolved_device = device
            return self._whisper
        with self._lock:
            if self._whisper is None or self._whisper_key != key:
                m = self._build(model, device, compute_type)
                # A CUDA model can load even when the runtime is broken (e.g. a
                # missing cublas DLL). Verify inference actually runs before keeping it.
                if device == "cuda" and not self._probe_inference(m):
                    print("[whisper] CUDA inference failed at runtime; falling back to CPU int8")
                    m = self._build(model, "cpu", "int8")
                    device, compute_type = "cpu", "int8"
                self._whisper = m
                self._whisper_key = (model, device, compute_type)
        self._resolved_device = device
        return self._whisper

    def _build(self, model: str, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        try:
            return WhisperModel(model, device=device, compute_type=compute_type)
        except Exception as exc:
            if device == "cuda":
                print(f"[whisper] CUDA model load failed ({compute_type}: {exc}); falling back to CPU int8")
                return WhisperModel(model, device="cpu", compute_type="int8")
            raise

    @staticmethod
    def _probe_inference(model) -> bool:
        """Run one tiny (1s of silence) inference to confirm CUDA actually works."""
        import numpy as np

        try:
            segs, _ = model.transcribe(
                np.zeros(1600, dtype="float32"), beam_size=1, language="en", vad_filter=False
            )
            for _ in segs:
                pass
            return True
        except Exception as exc:
            print(f"[whisper] CUDA probe failed: {exc}")
            return False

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
    def _resolve_provider(self) -> str:
        """Pick the backend. 'auto' = whisper.cpp if it's built, else faster-whisper.
        An explicit provider (whisper / whisper_cpp / openai) is always honored."""
        p = config.get().stt.provider
        if p == "auto":
            return "whisper_cpp" if whisper_cpp.is_available() else "whisper"
        return p

    def describe(self) -> Dict:
        resolved = self._resolve_provider()
        cfg = config.get()
        out: Dict = {"provider": cfg.stt.provider, "resolved": resolved}
        if resolved == "whisper":
            out["model"] = cfg.stt.whisper.model
            out["device"] = self.device_in_use()
        elif resolved == "whisper_cpp":
            out["model"] = cfg.stt.whisper_cpp.model
            from .whisper_cpp_lib import WhisperCppLib
            mode = "in-process (model resident)" if WhisperCppLib._bridge_path() is not None else "CLI"
            last = whisper_cpp.last_run()
            out["device"] = (
                f"{last.get('device') or 'auto'} via {mode}"
                if whisper_cpp.is_available()
                else "not built (falls back to faster-whisper)"
            )
        else:  # openai
            out["model"] = cfg.stt.openai.model
        return out

    def transcribe(self, data: bytes) -> Dict:
        provider = self._resolve_provider()
        if provider == "whisper_cpp":
            try:
                return whisper_cpp.transcribe(data)
            except WhisperCppUnavailable as exc:
                print(f"[stt] whisper.cpp unavailable ({exc}); falling back to faster-whisper (CPU)")
                return self.transcribe_whisper(data)
        if provider == "whisper":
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

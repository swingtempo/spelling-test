"""Text-to-speech.

Three back-ends:

* **Kokoro** (default) -- the bundled Kokoro-82M ONNX model. Kokoro is widely
  regarded as producing the most natural, correctly-pronounced open-source
  English speech, so it is the default and the best choice for a spelling app
  where pronunciation accuracy matters.
* **espeak-ng** -- a small, fully-offline formant synthesiser. Robotically
  bad, but it can be given the word's curated pronunciation as a phoneme
  string (``/.../``), which is the only way to *force* a reading. Quality is
  intentionally poor; accuracy of the reading is the point.
* **OpenAI-compatible** -- any server exposing ``POST /audio/speech`` (OpenAI,
  Groq, etc.), configured in ``config.json``.

The Kokoro model is loaded once and cached.
"""

from __future__ import annotations

import ctypes
import io
import struct
import threading
from typing import Optional, Tuple

import requests

from .config import config

# espeak-ng C types (module scope: a nested class body cannot see the outer
# class's locals, so the hook struct must live at module level).
_ESPEAK_PHO_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int)
_ESPEAK_SAMP_CB = ctypes.CFUNCTYPE(None, ctypes.c_int16)


class _EspeakHooks(ctypes.Structure):
    """espeak_ng_OUTPUT_HOOKS — per-sample callbacks (see espeak_ng.h)."""

    _fields_ = [
        ("outputPhoSymbol", _ESPEAK_PHO_CB),
        ("outputSilence", _ESPEAK_SAMP_CB),
        ("outputVoiced", _ESPEAK_SAMP_CB),
        ("outputUnvoiced", _ESPEAK_SAMP_CB),
    ]


class TTSService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kokoro = None
        self._kokoro_sig = None
        self._espeak = None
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

    # -- espeak-ng -----------------------------------------------------------
    # Kokoro-style voice prefix -> espeak-ng voice name (matched against the
    # engine's own voice list below).
    _ESPEAK_VOICE_MAP = {
        "af": "en-us", "am": "en-us", "bf": "en-gb", "bm": "en-gb",
        "ef": "es", "em": "es", "ff": "fr", "hf": "hi", "if": "it", "im": "it",
        "jf": "ja", "jm": "ja", "pf": "pl", "pm": "pl", "zf": "cmn", "zm": "cmn",
    }

    def _espeak_lib(self):
        """Load + initialise the bundled espeak-ng library (via the
        espeakng-loader pip package, which ships the DLL + the whole
        espeak-ng-data set). Returns the ctypes lib, or None."""
        if self._espeak is not None:
            return self._espeak
        with self._lock:
            if self._espeak is not None:
                return self._espeak
            try:
                import espeakng_loader
                espeakng_loader.make_library_available()  # DLL search path
                lib = espeakng_loader.load_library()
                # The DLL's compiled-in data dir is stale; point it at the
                # data that ships with the package.
                lib.espeak_ng_InitializePath.argtypes = [ctypes.c_char_p]
                lib.espeak_ng_InitializePath(espeakng_loader.get_data_path().encode())
                lib.espeak_ng_Initialize.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
                if lib.espeak_ng_Initialize(None) != 0:  # ENS_OK
                    return None
                # Synchronous mode: espeak_ng_Synthesize blocks until done and
                # audio arrives through the hooks below (not the sound card).
                lib.espeak_ng_InitializeOutput.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
                lib.espeak_ng_InitializeOutput(0x1, 2000, None)  # ENOUTPUT_MODE_SYNCHRONOUS
            except Exception:
                return None
            # espeak-ng is single-threaded; synthesis is serialised on _lock.
            self._espeak = lib
            return self._espeak

    def synthesize_espeak(self, text: str, voice: Optional[str] = None,
                         phoneme_text: Optional[str] = None) -> bytes:
        """Read ``text`` with espeak-ng. If ``phoneme_text`` is given (e.g. the
        word's curated pronunciation wrapped in ``/.../``), that is what is
        spoken — the only way to force a specific reading."""
        lib = self._espeak_lib()
        if lib is None:
            raise RuntimeError(
                "espeak-ng unavailable (pip install espeakng-loader, then restart)")
        target = self._ESPEAK_VOICE_MAP.get((voice or "am_michael").split("_", 1)[0], "en-us")
        lib.espeak_ng_SetVoiceByName.argtypes = [ctypes.c_char_p]
        if lib.espeak_ng_SetVoiceByName(target.encode()) != 0:  # ENS_OK
            lib.espeak_ng_SetVoiceByName(b"en-us")  # fall back to a safe default
        lib.espeak_ng_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.espeak_ng_SetParameter(1, 150, 0)   # ESPEEK_PARAMETER_SPEED
        lib.espeak_ng_SetParameter(2, 50, 0)    # ESPEEK_PARAMETER_PITCH

        samples: list[int] = []

        def _pho(_code, _type):  # noqa: ANN001 - C callback
            pass

        def _samp(value):
            samples.append(int(value))

        # Keep the CFUNCTYPE objects alive for the duration of the call.
        refs = [_ESPEAK_PHO_CB(_pho)] + [_ESPEAK_SAMP_CB(_samp) for _ in range(3)]
        hooks = _EspeakHooks(*refs)
        lib.espeak_ng_SetOutputHooks.argtypes = [ctypes.POINTER(_EspeakHooks)]
        lib.espeak_ng_SetOutputHooks(ctypes.byref(hooks))

        payload = (phoneme_text or text).encode("utf-8")
        lib.espeak_ng_Synthesize.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
            ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
        uid = ctypes.c_uint(0)
        # Same flags the espeak-ng CLI uses: espeakCHARS_AUTO (0) |
        # espeakPHONEMES (0x100, enables [[...]] phoneme-input mode) |
        # espeakENDPAUSE (0x1000). Without espeakPHONEMES, [[...]] in the
        # text is NOT treated as phonemes.
        ret = lib.espeak_ng_Synthesize(
            payload, len(payload), 0, 0, 0, 0x100 | 0x1000, ctypes.byref(uid), None)
        if ret != 0 and ret != 0x10000EFF:  # ENS_OK / ENS_SPEECH_STOPPED
            raise RuntimeError(f"espeak-ng synthesize failed (status {ret:#x})")
        if not samples:
            raise RuntimeError("espeak-ng produced no audio (bad input?)")

        lib.espeak_ng_GetSampleRate.argtypes = []
        lib.espeak_ng_GetSampleRate.restype = ctypes.c_int
        pcm = b"".join(struct.pack("<h", s) for s in samples)
        return _wrap_wav16(pcm, lib.espeak_ng_GetSampleRate() or 22050)

    # -- public API ----------------------------------------------------------
    def synthesize(self, text: str, voice: Optional[str] = None,
                   provider: Optional[str] = None,
                   phoneme_text: Optional[str] = None) -> bytes:
        cfg = config.get()
        provider = provider or cfg.tts.provider
        if provider == "kokoro":
            return self.synthesize_kokoro(text, voice or cfg.tts.kokoro.voice)
        if provider == "espeak":
            return self.synthesize_espeak(text, voice, phoneme_text)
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


def _wrap_wav16(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit mono PCM in a WAV header."""
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm)
    return buf.getvalue()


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

"""Optional Whisper via ``whisper.cpp`` (ggml) — Vulkan / CUDA / CPU.

Two modes (the in-process one is preferred):

* **In-process** (default when the bridge is built): the model is loaded ONCE
  into a resident context via a tiny C shim (``native/whisper_bridge.c`` →
  ``whisper_bridge.so``), and each request runs ``whisper_full_with_state`` on
  a pooled state. No per-request process spawn, no model reload.
* **CLI** (fallback): the one-shot ``whisper-cli`` binary on a 16-bit WAV —
  used when the bridge is missing or a run fails (it reloads the model on
  every run).

It is used when ``stt.provider == "whisper_cpp"`` (or ``auto`` and the bridge
is built). When the backend is unavailable entirely, the caller
(``stt_service``) falls back to the built-in faster-whisper, so the app never
breaks.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Dict, Optional

from .config import ROOT, config
from .whisper_cpp_lib import WhisperCppLib, WhisperCppLibUnavailable, whisper_cpp_lib


class WhisperCppUnavailable(RuntimeError):
    """Raised when whisper.cpp isn't built/present or a run fails."""


class WhisperCppService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_device: str = ""
        self._last_gpu_index: Optional[int] = None

    # -- locating the built artifacts --------------------------------------
    def _dir(self) -> Path:
        return ROOT / "models" / "whisper_cpp"

    def _resolve_binary(self) -> Optional[Path]:
        name = config.get().stt.whisper_cpp.binary
        d = self._dir()
        for candidate in (d / name, d / (name + ".exe")):
            if candidate.exists():
                return candidate
        return None

    def _paths(self) -> tuple[Optional[Path], Path]:
        wc = config.get().stt.whisper_cpp
        d = self._dir()
        return self._resolve_binary(), d / wc.model

    def is_available(self) -> bool:
        """In-process lib (bridge present) preferred; the CLI binary + model
        as a fallback (one-shot, reloads the model on every run)."""
        if WhisperCppLib._bridge_path() is not None:
            return True
        binary, model = self._paths()
        return binary is not None and model.exists()

    def last_run(self) -> Dict:
        """Device (+ GPU index) of the most recent transcription. After the
        startup warmup (which loads the model directly through the lib), the
        device is still known from the lib's backend list."""
        device = self._last_device or whisper_cpp_lib.device()
        # device() is "cpu" until the model has been loaded; report None then
        # so the UI can say "device shown after the first transcription".
        if self._last_device or whisper_cpp_lib.system_info():
            return {"device": device, "gpu_index": self._last_gpu_index}
        return {"device": None, "gpu_index": self._last_gpu_index}

    # -- audio -> 16-bit mono WAV (whisper-cli requires 16-bit WAV) --------
    @staticmethod
    def _audio_to_int16_wav(data: bytes) -> bytes:
        import av
        import numpy as np

        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("No audio stream in the uploaded file")
            stream = container.streams.audio[0]
            frames = []
            for f in container.decode(audio=0):
                raw = f.to_ndarray()
                mono = raw.mean(axis=0) if raw.ndim == 2 else raw
                mono = mono.astype("float32")
                if raw.dtype == np.int16:
                    mono = mono / 32768.0
                elif raw.dtype == np.int32:
                    mono = mono / 2147483648.0
                elif raw.dtype == np.uint8:
                    mono = (mono - 128.0) / 128.0
                frames.append(mono)
            if not frames:
                raise ValueError("Could not decode audio")
            arr = np.concatenate(frames, axis=0)
            target = int(stream.rate)
            if target != 16000:
                n = int(len(arr) * 16000 / target)
                arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr)
        arr = np.clip(arr, -1.0, 1.0)
        pcm = (arr * 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()

    # -- public API --------------------------------------------------------
    def transcribe(self, data: bytes) -> Dict:
        """Transcribe an upload. Preferred path: the in-process whisper.cpp
        library (model loaded once, kept resident). If the bridge is missing
        or the run fails, fall back to the one-shot CLI binary."""
        cfg = config.get()
        wc = cfg.stt.whisper_cpp
        if WhisperCppLib._bridge_path() is not None:
            try:
                audio = self._audio_to_16k_float(data)
                res = whisper_cpp_lib.transcribe(
                    str(self._model_path()), audio, language=wc.language or "en",
                    n_threads=wc.threads, beam_size=5,
                )
                # The lib verified the GPU for real (it initialised the exact
                # device whisper.cpp initialises for the context).
                info = whisper_cpp_lib.system_info()
                self._last_device = whisper_cpp_lib.device()
                self._last_gpu_index = None
                return {
                    "text": res["text"],
                    "language": wc.language or "en",
                    "backend": "whisper.cpp (in-process)",
                    "device": self._last_device,
                    "model": wc.model,
                    "system_info": info,
                }
            except WhisperCppLibUnavailable as exc:
                print(f"[stt] in-process whisper.cpp failed ({exc}); trying the CLI binary")
        return self._transcribe_cli(data)

    def _model_path(self) -> Path:
        return self._dir() / config.get().stt.whisper_cpp.model

    @staticmethod
    def _audio_to_16k_float(data: bytes) -> "np.ndarray":
        """Decode to a 16 kHz mono float32 array (whisper.cpp's input format)."""
        import av
        import numpy as np

        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("No audio stream in the uploaded file")
            stream = container.streams.audio[0]
            frames = []
            for f in container.decode(audio=0):
                raw = f.to_ndarray()
                mono = raw.mean(axis=0) if raw.ndim == 2 else raw
                mono = mono.astype("float32")
                if raw.dtype == np.int16:
                    mono = mono / 32768.0
                elif raw.dtype == np.int32:
                    mono = mono / 2147483648.0
                elif raw.dtype == np.uint8:
                    mono = (mono - 128.0) / 128.0
                frames.append(mono)
            if not frames:
                raise ValueError("Could not decode audio")
        arr = np.concatenate(frames, axis=0)
        if arr.size == 0:
            raise ValueError("Decoded audio is empty")
        if stream.rate != 16000:
            n = int(len(arr) * 16000 / stream.rate)
            arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr)
        return arr.astype(np.float32)

    # -- CLI fallback (one-shot; reloads the model on every run) ------------
    def _transcribe_cli(self, data: bytes) -> Dict:
        binary, model = self._paths()
        if binary is None:
            raise WhisperCppUnavailable(
                "whisper-cli not found in models/whisper_cpp/ - run start.sh to build it"
            )
        if not model.exists():
            raise WhisperCppUnavailable(
                f"whisper model '{model.name}' not found in models/whisper_cpp/ - run start.sh to download it"
            )

        cfg = config.get()
        wc = cfg.stt.whisper_cpp
        with tempfile.TemporaryDirectory(prefix="spstt-wcpp-") as tmp:
            wav_path = Path(tmp) / "clip.wav"
            wav_path.write_bytes(self._audio_to_int16_wav(data))

            cmd = [str(binary), "-m", str(model), "-f", str(wav_path)]
            if wc.language not in ("", "auto"):
                cmd += ["-l", wc.language]
            if wc.threads and wc.threads > 0:
                cmd += ["-t", str(wc.threads)]
            # -nt: no timestamps, -otxt: write a .txt transcript, -of: output file
            # path WITHOUT extension (new CLI; the old "-ot" flag is now a time
            # offset and takes a number).
            cmd += ["-nt", "-otxt", "-of", str(Path(tmp) / "clip")]

            with self._lock:
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                except subprocess.TimeoutExpired:
                    raise WhisperCppUnavailable("whisper-cli timed out")

            # Prefer the .txt file the CLI wrote; fall back to stdout.
            text = ""
            txt_files = list(Path(tmp).glob("*.txt"))
            if txt_files:
                text = txt_files[0].read_text().strip()
            if not text:
                text = self._parse_stdout(proc.stdout)

            combined = (proc.stdout or "") + (proc.stderr or "")
            if "ggml_vulkan" in combined or "VULKAN = 1" in combined:
                device = "vulkan"
            elif "ggml_cuda" in combined or "CUDA = 1" in combined or "CUDA_COMPUTE" in combined:
                device = "cuda"
            else:
                device = "cpu"
            # Which GPU (if any) it ran on. Newer builds print
            # "whisper_backend_init_gpu: found GPU device 0: Vulkan0 ..."; older
            # ones print "main: using VULKAN device 0 ...".
            import re as _re
            m = (_re.search(r"main: using (?:VULKAN|CUDA) device (\d+)", combined)
                 or _re.search(r"found GPU device (\d+): (?:Vulkan|CUDA)", combined))
            gpu_index = int(m.group(1)) if m else None
            self._last_device = device
            self._last_gpu_index = gpu_index

            if not text and proc.returncode != 0:
                raise WhisperCppUnavailable(
                    f"whisper-cli exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}"
                )

            return {
                "text": text,
                "language": wc.language or "en",
                "backend": "whisper.cpp",
                "device": device,
                "model": wc.model,
            }

    @staticmethod
    def _parse_stdout(stdout: str) -> str:
        """Best-effort: pull the transcription out of whisper-cli stdout."""
        if not stdout:
            return ""
        lines = []
        for line in stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(
                (
                    "system_info:", "[whisper]", "whisper_init", "main: processing",
                    "whisper_ctx_init", "whisper_state",
                )
            ):
                continue
            lines.append(s)
        return " ".join(lines).strip()


# Module-level singleton.
whisper_cpp = WhisperCppService()

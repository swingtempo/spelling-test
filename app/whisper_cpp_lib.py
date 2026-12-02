"""In-process whisper.cpp via a tiny C bridge (native/whisper_bridge.c).

The model is loaded ONCE into a context and kept resident; each request runs
``whisper_full_with_state`` on a pooled state (default: one, serialised). This
avoids the per-request process spawn + model reload of the CLI backend.

The bridge is compiled by start.sh into ``third_party/whisper.cpp/build/bin/
whisper_bridge.so`` (RUNPATH=$ORIGIN, next to the whisper/ggml libraries).
"""

from __future__ import annotations

import ctypes
import logging
import queue
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import ROOT

log = logging.getLogger(__name__)


class WhisperCppLibUnavailable(RuntimeError):
    """The bridge / whisper.cpp libraries are missing or failed to load."""


class WhisperCppLib:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: "queue.Queue[ctypes.c_void_p]" | None = None
        self._ctx = None
        self._lib: Optional[ctypes.CDLL] = None
        self._system_info: str = ""
        self._model_path: str = ""
        self._gpu_probe: str = ""   # e.g. "Vulkan0 (ok)" / "Vulkan0 (init failed - will run on CPU)" / "cpu"
        self._gpu_name: str = ""

    # -- loading -------------------------------------------------------------
    @staticmethod
    def _bridge_path() -> Optional[Path]:
        candidates = [
            ROOT / "third_party" / "whisper.cpp" / "build" / "bin" / "whisper_bridge.so",
            ROOT / "models" / "whisper_cpp" / "whisper_bridge.so",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _load_lib(self) -> ctypes.CDLL:
        p = self._bridge_path()
        if p is None:
            raise WhisperCppLibUnavailable(
                "whisper_bridge.so not found - build it with start.sh"
            )
        lib = ctypes.CDLL(str(p))
        lib.wb_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.wb_init.restype = ctypes.c_void_p
        lib.wb_new_state.argtypes = [ctypes.c_void_p]
        lib.wb_new_state.restype = ctypes.c_void_p
        lib.wb_transcribe.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.wb_transcribe.restype = ctypes.c_int
        lib.wb_n_segments.argtypes = [ctypes.c_void_p]
        lib.wb_n_segments.restype = ctypes.c_int
        lib.wb_segment_text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.wb_segment_text.restype = ctypes.c_char_p
        lib.wb_segment_t0.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.wb_segment_t0.restype = ctypes.c_int64
        lib.wb_segment_t1.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.wb_segment_t1.restype = ctypes.c_int64
        lib.wb_system_info.restype = ctypes.c_char_p
        lib.wb_free_state.argtypes = [ctypes.c_void_p]
        lib.wb_free.argtypes = [ctypes.c_void_p]
        lib.wb_backend_names.restype = ctypes.c_char_p
        lib.wb_probe_gpu.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.wb_probe_gpu.restype = ctypes.c_char_p
        return lib

    def _ensure(self, model_path: str) -> None:
        """Load the model once (and build the state pool). Idempotent."""
        with self._lock:
            if self._states is not None and self._model_path == model_path:
                return
            if self._states is not None:  # model changed -> tear down
                self._teardown_locked()

            self._lib = self._load_lib()
            ctx = self._lib.wb_init(model_path.encode(), 1, 0)
            if not ctx:
                raise WhisperCppLibUnavailable(f"failed to load model {model_path}")
            self._ctx = ctx
            self._states = queue.Queue()
            # The context owns the model; extra states hold per-request buffers.
            # One state is the memory-safe default (medium.en context ~2 GB).
            for _ in range(max(1, int(__import__("os").environ.get("WCPP_STATES", "1")))):
                st = self._lib.wb_new_state(ctx)
                if not st:
                    raise WhisperCppLibUnavailable("failed to create a whisper state")
                self._states.put(st)
            self._model_path = model_path
            self._system_info = self._lib.wb_system_info().decode(errors="replace")
            # Verify the GPU for real: initialising the selected device the same
            # way whisper.cpp does proves the context will run on it (a silent
            # CPU fallback happens if this fails).
            name = ctypes.create_string_buffer(64)
            self._gpu_probe = self._lib.wb_probe_gpu(0, name, 64).decode(errors="replace")
            self._gpu_name = name.value.decode(errors="replace")
            log.info("whisper.cpp (in-process) ready: %d state(s), GPU: %s", self._states.qsize(), self._gpu_probe)

    def _teardown_locked(self) -> None:
        if self._states is not None:
            while not self._states.empty():
                try:
                    self._lib.wb_free_state(self._states.get_nowait())
                except queue.Empty:
                    break
        if self._ctx:
            self._lib.wb_free(self._ctx)
        self._states = None
        self._ctx = None

    # -- public API ----------------------------------------------------------
    def system_info(self) -> str:
        """whisper.cpp's system-info banner (backends compiled in). Empty until
        the model has been loaded."""
        return self._system_info

    def backends(self) -> str:
        """Registered ggml backends with >= 1 device, e.g. 'Vulkan;CPU;'."""
        with self._lock:
            if self._lib is None:
                return ""
            try:
                return self._lib.wb_backend_names().decode(errors="replace")
            except Exception:
                return ""

    def device(self) -> str:
        """Where the context actually runs: 'vulkan' / 'cuda' / 'cpu'.

        Based on a REAL initialisation of the selected GPU device (the exact
        operation whisper.cpp performs when creating the context). 'cpu' also
        covers the silent-fallback case (GPU present but failed to init)."""
        if not self._gpu_probe:
            return "cpu"
        if "(ok)" in self._gpu_probe:
            low = self._gpu_probe.lower()
            return "vulkan" if "vulkan" in low else ("cuda" if "cuda" in low else "gpu")
        return "cpu"

    def transcribe(self, model_path: str, samples: np.ndarray,
                   language: str = "en", n_threads: int = 0,
                   beam_size: int = 5) -> Dict:
        """Transcribe 16 kHz mono float32 samples (in-memory, model resident)."""
        self._ensure(model_path)
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        buf = (ctypes.c_float * arr.size).from_buffer_copy(arr)
        state = self._states.get()
        try:
            rc = self._lib.wb_transcribe(
                self._ctx, state, buf, arr.size,
                (language or "").encode(), n_threads, beam_size,
            )
            if rc != 0:
                raise WhisperCppLibUnavailable(f"whisper_full_with_state failed ({rc})")
            n = self._lib.wb_n_segments(state)
            segments: List[Dict] = []
            for i in range(n):
                t = self._lib.wb_segment_text(state, i).decode(errors="replace").strip()
                segments.append({
                    "text": t,
                    "t0": self._lib.wb_segment_t0(state, i),
                    "t1": self._lib.wb_segment_t1(state, i),
                })
            return {
                "text": " ".join(s["text"] for s in segments).strip(),
                "segments": segments,
            }
        finally:
            self._states.put(state)

    @staticmethod
    def detect_backend(info: str, backends: str = "") -> str:
        """Fallback-only guess (banner / registered backends). Prefer the real
        device probe (``device()``)."""
        blob = f"{backends} {info}".lower()
        if "vulkan" in blob:
            return "vulkan"
        if "cuda" in blob:
            return "cuda"
        return "cpu"


# Module-level singleton.
whisper_cpp_lib = WhisperCppLib()

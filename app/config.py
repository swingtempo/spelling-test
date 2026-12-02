"""Configuration loading for the Spelling Bee Studio.

Configuration is read from ``config.json`` (next to the app) and can be
overridden with environment variables (``SPSTT_*``). The web UI can also read
and write the live configuration through the API, which persists changes back
to ``config.json``.

Three back-ends are configurable:

* ``tts`` -- either the built-in Kokoro model (best natural English
  pronunciation) or any OpenAI-compatible ``/audio/speech`` server.
* ``stt`` -- either the built-in faster-whisper model or any
  OpenAI-compatible ``/audio/transcriptions`` server.
* ``llm`` -- any OpenAI-compatible ``/chat/completions`` server used to
  interpret the learner's answer and to answer questions about a word.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


# --- default configuration ---------------------------------------------------

def _default_config() -> Dict[str, Any]:
    return {
        "tts": {
            # "kokoro" = built-in (bundled model files) | "openai" = remote server
            "provider": "kokoro",
            "kokoro": {
                "model": "models/kokoro/model.onnx",
                "voices": "models/kokoro/voices-v1.0.bin",
                # Kokoro English voices: af_*, am_*, bf_*, bm_*
                # "am_michael" is a warm American-male voice and the default.
                "voice": "am_michael",
            },
            "openai": {
                "base_url": "",        # e.g. https://api.openai.com/v1
                "api_key": "",
                "model": "tts-1",
                "voice": "alloy",
            },
        },
        "stt": {
            # "auto" = best available: whisper.cpp (Vulkan/CUDA/CPU) if it is
            # built, else faster-whisper (CUDA/CPU). Or pin one explicitly:
            # "whisper" (faster-whisper) | "whisper_cpp" | "openai" (remote).
            "provider": "auto",
            "whisper": {
                # "medium.en" is a good speed/accuracy balance for short words.
                # Use "large-v3-turbo" for the most accurate (slower) results,
                # or "small.en" / "base.en" for the fastest.
                "model": "medium.en",
                # "auto" = use a CUDA GPU if one is present, otherwise CPU.
                # Set "cuda" to force a GPU, "cpu" to force CPU.
                "device": "auto",
                # "auto" = float16 on CUDA / int8 on CPU (good speed + size balance).
                "compute_type": "auto",
            },
            # whisper.cpp (ggml): built + model placed in models/whisper_cpp/ by
            # start.sh. Use a Vulkan build for AMD/Intel GPUs, or CUDA for NVIDIA.
            "whisper_cpp": {
                "model": "ggml-medium.en.bin",
                "binary": "whisper-cli",
                "language": "en",
                "threads": 0,
            },
            "openai": {
                "base_url": "",
                "api_key": "",
                "model": "whisper-1",
            },
        },
        "llm": {
            "base_url": "",           # e.g. https://api.openai.com/v1
            "api_key": "",
            "model": "",             # e.g. gpt-4o-mini
            "temperature": 0.3,
            "max_tokens": 600,
        },
        # Optional: how the app is described to the model.
        "app_name": "Spelling Bee Studio",
    }


@dataclass
class TTSOpenAI:
    base_url: str = ""
    api_key: str = ""
    model: str = "tts-1"
    voice: str = "alloy"


@dataclass
class TTSCokoro:
    model: str = "models/kokoro/model.onnx"
    voices: str = "models/kokoro/voices-v1.0.bin"
    voice: str = "am_michael"


@dataclass
class TTSConfig:
    provider: str = "kokoro"
    kokoro: TTSCokoro = field(default_factory=TTSCokoro)
    openai: TTSOpenAI = field(default_factory=TTSOpenAI)


@dataclass
class STTWhisper:
    model: str = "medium.en"
    device: str = "auto"        # "auto" | "cpu" | "cuda"   (auto = CUDA if a GPU is present, else CPU)
    compute_type: str = "auto"  # "auto" | "int8" | "float16" | "float32" (auto = f16 on CUDA, int8 on CPU)


@dataclass
class STTWhisperCpp:
    # File names inside models/whisper_cpp/ (built/downloaded by start.sh).
    model: str = "ggml-medium.en.bin"
    binary: str = "whisper-cli"
    language: str = "en"
    threads: int = 0  # 0 = let whisper.cpp auto-detect


@dataclass
class STTOpenAI:
    base_url: str = ""
    api_key: str = ""
    model: str = "whisper-1"


@dataclass
class STTConfig:
    provider: str = "auto"  # "auto" | "whisper" (faster-whisper) | "whisper_cpp" (Vulkan/CUDA/CPU) | "openai"
    whisper: STTWhisper = field(default_factory=STTWhisper)
    whisper_cpp: STTWhisperCpp = field(default_factory=STTWhisperCpp)
    openai: STTOpenAI = field(default_factory=STTOpenAI)


@dataclass
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.3
    max_tokens: int = 600


@dataclass
class AppConfig:
    tts: TTSConfig = field(default_factory=TTSConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    app_name: str = "Spelling Bee Studio"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm.base_url and self.llm.model)
        return bool(self.llm.base_url and self.llm.model)

    @property
    def tts_configured(self) -> bool:
        if self.tts.provider == "kokoro":
            return True
        return bool(self.tts.openai.base_url and self.tts.openai.model)

    @property
    def stt_configured(self) -> bool:
        if self.stt.provider in ("auto", "whisper", "whisper_cpp"):
            return True
        return bool(self.stt.openai.base_url and self.stt.openai.model)


def _resolve(p: str) -> str:
    """Resolve a path that may be relative to the project root."""
    if not p:
        return p
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str((ROOT / path).resolve())


class Config:
    """Mutable, process-wide configuration with env override + persistence."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = path
        self._data: Dict[str, Any] = self._load()
        self._apply_env(self._data)
        self._cfg: Optional[AppConfig] = None

    # -- loading -------------------------------------------------------------
    def _load(self) -> Dict[str, Any]:
        data = _default_config()
        if self.path.exists():
            try:
                user = json.loads(self.path.read_text(encoding="utf-8"))
                data = self._deep_merge(data, user)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[config] could not parse {self.path}: {exc}")
        return data

    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(base)
        for key, value in override.items():
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = Config._deep_merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out

    @staticmethod
    def _apply_env(data: Dict[str, Any]) -> None:
        env = os.environ
        def get(name: str) -> Optional[str]:
            return env.get(name)

        if v := get("SPSTT_TTS_PROVIDER"):
            data["tts"]["provider"] = v
        if v := get("SPSTT_TTS_VOICE"):
            data["tts"]["kokoro"]["voice"] = v
        if v := get("SPSTT_TTS_OPENAI_BASE_URL"):
            data["tts"]["openai"]["base_url"] = v
        if v := get("SPSTT_TTS_OPENAI_API_KEY"):
            data["tts"]["openai"]["api_key"] = v
        if v := get("SPSTT_TTS_OPENAI_MODEL"):
            data["tts"]["openai"]["model"] = v

        if v := get("SPSTT_STT_PROVIDER"):
            data["stt"]["provider"] = v
        if v := get("SPSTT_WHISPER_MODEL"):
            data["stt"]["whisper"]["model"] = v
        if v := get("SPSTT_WHISPER_DEVICE"):
            data["stt"]["whisper"]["device"] = v
        if v := get("SPSTT_STT_OPENAI_BASE_URL"):
            data["stt"]["openai"]["base_url"] = v
        if v := get("SPSTT_STT_OPENAI_API_KEY"):
            data["stt"]["openai"]["api_key"] = v
        if v := get("SPSTT_STT_OPENAI_MODEL"):
            data["stt"]["openai"]["model"] = v

        if v := get("SPSTT_LLM_BASE_URL"):
            data["llm"]["base_url"] = v
        if v := get("SPSTT_LLM_API_KEY"):
            data["llm"]["api_key"] = v
        if v := get("SPSTT_LLM_MODEL"):
            data["llm"]["model"] = v
        if v := get("SPSTT_LLM_TEMPERATURE"):
            try:
                data["llm"]["temperature"] = float(v)
            except ValueError:
                pass

    # -- access --------------------------------------------------------------
    @property
    def raw(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def get(self) -> AppConfig:
        # Always rebuild to reflect any live edits.
        return self._build()

    def _build(self) -> AppConfig:
        d = self._data
        return AppConfig(
            tts=TTSConfig(
                provider=d["tts"]["provider"],
                kokoro=TTSCokoro(
                    model=_resolve(d["tts"]["kokoro"]["model"]),
                    voices=_resolve(d["tts"]["kokoro"]["voices"]),
                    voice=d["tts"]["kokoro"]["voice"],
                ),
                openai=TTSOpenAI(
                    base_url=d["tts"]["openai"]["base_url"],
                    api_key=d["tts"]["openai"]["api_key"],
                    model=d["tts"]["openai"]["model"],
                    voice=d["tts"]["openai"]["voice"],
                ),
            ),
            stt=STTConfig(
                provider=d["stt"]["provider"],
                whisper=STTWhisper(
                    model=d["stt"]["whisper"]["model"],
                    device=d["stt"]["whisper"]["device"],
                    compute_type=d["stt"]["whisper"]["compute_type"],
                ),
                whisper_cpp=STTWhisperCpp(
                    model=d["stt"]["whisper_cpp"]["model"],
                    binary=d["stt"]["whisper_cpp"]["binary"],
                    language=d["stt"]["whisper_cpp"]["language"],
                    threads=int(d["stt"]["whisper_cpp"]["threads"]),
                ),
                openai=STTOpenAI(
                    base_url=d["stt"]["openai"]["base_url"],
                    api_key=d["stt"]["openai"]["api_key"],
                    model=d["stt"]["openai"]["model"],
                ),
            ),
            llm=LLMConfig(
                base_url=d["llm"]["base_url"],
                api_key=d["llm"]["api_key"],
                model=d["llm"]["model"],
                temperature=d["llm"].get("temperature", 0.3),
                max_tokens=d["llm"].get("max_tokens", 600),
            ),
            app_name=d.get("app_name", "Spelling Bee Studio"),
        )

    def update(self, patch: Dict[str, Any], persist: bool = True) -> None:
        self._data = self._deep_merge(self._data, patch)
        self._dirty = True
        if persist:
            self.save()

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def redacted(self) -> Dict[str, Any]:
        """Return config for the UI, masking secret values."""
        out = copy.deepcopy(self._data)
        for section, key in (("tts", "openai"), ("stt", "openai"), ("llm", None)):
            target = out[section]
            if key:
                target = target[key]
            if isinstance(target.get("api_key"), str) and target.get("api_key"):
                target["api_key"] = "••••" + str(target["api_key"])[-4:]
        return out


# A single process-wide instance.
config = Config()

"""FastAPI application for the Spelling Bee Studio.

Endpoints
---------
- ``GET  /api/health``        -- status of the TTS / STT / LLM back-ends
- ``GET  /api/categories``   -- difficulty levels with word counts
- ``GET  /api/words``        -- word list, filtered by ``?categories=a,b``
- ``GET  /api/voices``       -- available voices (Kokoro)
- ``POST /api/tts``          -- synthesize speech for a word  -> audio/wav
- ``POST /api/stt``          -- transcribe an uploaded recording
- ``POST /api/interpret``    -- LLM judgment of a spoken answer
- ``POST /api/ask``          -- LLM (or CSV) answer to a structured question
- ``GET  /api/config``       -- live configuration (secrets masked)
- ``POST /api/config``       -- update + persist configuration

The single-page front-end lives in ``static/`` and is served at ``/``.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import config
from .gpu_info import list_gpus, platform_str
from .llm_service import LLMError, llm
from .stt_service import stt
from .tts_service import tts
from .whisper_cpp_service import whisper_cpp
from .wordbank import get_wordbank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(ROOT, "static")

app = FastAPI(title="Spelling Bee Studio", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache(request, call_next):
    """Never let browsers cache the front-end (this app is iterated on a lot)."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


# --------------------------------------------------------------- request models
class TTSRequest(BaseModel):
    word: str
    voice: Optional[str] = None
    text: Optional[str] = None  # optional override (e.g. read the definition)
    provider: Optional[str] = None  # force a specific engine (e.g. "espeak")
    phoneme_text: Optional[str] = None  # e.g. the word's pronunciation as /vi dʒ ə l ə n t/ (espeak)


class InterpretRequest(BaseModel):
    word: str
    transcript: str


class AskRequest(BaseModel):
    word: str
    question: str = "definition"  # definition | part_of_speech | language_of_origin | example_sentence
    question_text: Optional[str] = None  # free-form question


class ConfigRequest(BaseModel):
    # Only accept the known top-level sections for safety.
    tts: Optional[dict] = None
    stt: Optional[dict] = None
    llm: Optional[dict] = None
    app_name: Optional[str] = None


# ------------------------------------------------------------- health / meta
@app.get("/api/health")
def health():
    cfg = config.get()
    # Human-friendly TTS label (a model path is useless in the status line).
    if cfg.tts.provider == "kokoro":
        tts_model = "Kokoro-82M"
    elif cfg.tts.provider == "espeak":
        tts_model = "espeak-ng"
    else:
        tts_model = cfg.tts.openai.model or "remote TTS"
    return {
        "ok": True,
        "llm": llm.is_configured(),
        "tts": {
            "provider": cfg.tts.provider,
            "configured": cfg.tts_configured,
            "model": tts_model,
        },
        "stt": {"configured": cfg.stt_configured, **stt.describe()},
    }


@app.get("/api/devices")
def devices():
    """Which device (CPU or GPU) each component runs on, and the GPUs present
    (name + PCI bus address)."""
    cfg = config.get()
    gpus = list_gpus()

    def gpu_dict(i: int) -> Optional[Dict]:
        g = gpus[i]
        return {"name": g["name"], "pci_id": g["pci_id"], "vendor": g.get("vendor", "")}

    # --- STT: resolve which GPU (if any) it runs on -------------------------
    stt_dev: str = "cpu"
    stt_note = ""
    stt_gpu = None
    resolved = stt.describe().get("resolved")
    if resolved == "whisper":
        d = stt.device_in_use()
        if d == "cuda":
            stt_dev = "gpu"
            # faster-whisper/CTranslate2 is CUDA-only -> the first NVIDIA card
            idx = next((i for i, g in enumerate(gpus) if g.get("vendor") == "NVIDIA"), 0)
            stt_gpu = gpu_dict(idx)
            stt_note = "faster-whisper on CUDA (first NVIDIA GPU)"
        else:
            stt_note = "faster-whisper on CPU (no usable CUDA GPU)"
    elif resolved == "whisper_cpp":
        last = whisper_cpp.last_run()
        d = last.get("device")
        if d in ("vulkan", "cuda"):
            stt_dev = "gpu"
            idx = last.get("gpu_index")
            if idx is None:
                # No index reported yet (or pre-1.4 CLI): attribute to the most
                # likely card -- a non-NVIDIA GPU for Vulkan (whisper.cpp on
                # AMD), else the first GPU.
                idx = next((i for i, g in enumerate(gpus) if g.get("vendor") != "NVIDIA"), 0)
            stt_gpu = gpu_dict(idx)
            stt_note = f"whisper.cpp on {d.upper()} (GPU index {idx})"
        elif d:
            stt_note = f"whisper.cpp on {d.upper()}"
        else:
            stt_note = "whisper.cpp (auto) — device shown after the first transcription"
    elif resolved == "openai":
        stt_dev = "remote"
        stt_note = "remote OpenAI-compatible API"
    else:
        stt_note = stt.describe().get("device") or ""

    # --- TTS ------------------------------------------------------------------
    p = cfg.tts.provider
    if p == "kokoro":
        tts_row = {"provider": p, "device": "cpu", "note": "Kokoro-82M (ONNX Runtime, CPU)"}
    elif p == "espeak":
        tts_row = {"provider": p, "device": "cpu", "note": "espeak-ng (CPU)"}
    else:
        tts_row = {"provider": p, "device": "remote", "note": "remote OpenAI-compatible API"}

    # --- LLM ------------------------------------------------------------------
    llm_row = {"configured": llm.is_configured(),
              "device": "remote" if llm.is_configured() else "cpu",
              "note": "remote API" if llm.is_configured() else "built-in judge (no LLM configured)"}

    return {
        "platform": platform_str(),
        "gpus": gpus,
        "services": {
            "stt": {"provider": cfg.stt.provider, "resolved": resolved, "device": stt_dev, "gpu": stt_gpu, "note": stt_note},
            "tts": tts_row,
            "llm": llm_row,
        },
    }


@app.get("/api/categories")
def categories():
    wb = get_wordbank()
    return {"categories": wb.categories, "counts": wb.counts()}


@app.get("/api/words")
def words(categories: Optional[str] = None):
    wb = get_wordbank()
    cats = [c for c in (categories or "").split(",") if c] if categories else None
    result = wb.filter(cats)
    return {"words": [w.to_dict() for w in result], "count": len(result)}


@app.get("/api/voices")
def voices():
    return {
        "voices": tts.voices(),
        # The server's configured default (e.g. am_michael) — the front-end uses
        # this when the user has no saved preference yet.
        "selected": config.get().tts.kokoro.voice if config.get().tts.provider == "kokoro" else "",
    }


# ------------------------------------------------------------------ tts / stt
@app.post("/api/tts")
async def api_tts(req: TTSRequest):
    text = req.text or req.word
    if not text:
        raise HTTPException(400, "word or text required")
    try:
        audio = await anyio.to_thread.run_sync(
            tts.synthesize, text, req.voice, req.provider, req.phoneme_text)
    except FileNotFoundError as exc:
        raise HTTPException(500, f"TTS model not found. Run `python download_models.py`. ({exc})")
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"TTS failed: {exc}")
    return Response(content=audio, media_type="audio/wav")


@app.post("/api/stt")
async def api_stt(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty upload")
    try:
        result = await anyio.to_thread.run_sync(stt.transcribe, data)
    except Exception as exc:
        raise HTTPException(502, f"STT failed: {exc}")
    return result


# --------------------------------------------------------------------- llm
def _must_get_word(word: str):
    wb = get_wordbank()
    w = wb.get(word)
    if w is None:
        raise HTTPException(404, f"unknown word: {word}")
    return w


@app.post("/api/interpret")
def api_interpret(req: InterpretRequest):
    w = _must_get_word(req.word)
    try:
        return llm.interpret(w, req.transcript)
    except LLMError as exc:
        raise HTTPException(502, str(exc))


@app.post("/api/ask")
def api_ask(req: AskRequest):
    w = _must_get_word(req.word)
    try:
        if req.question_text:
            return llm.ask_free(w, req.question_text)
        return llm.ask(w, req.question)
    except LLMError as exc:
        raise HTTPException(502, str(exc))


# ------------------------------------------------------------------- config
@app.get("/api/config")
def get_config():
    return config.redacted()


@app.post("/api/config")
def set_config(req: ConfigRequest):
    patch = {k: v for k, v in req.dict(exclude_none=True).items()}
    if not patch:
        raise HTTPException(400, "no fields to update")
    config.update(patch, persist=True)
    return {"ok": True, "config": config.redacted()}


# --------------------------------------------------------------- static front
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# Convenience for running with ``python -m app.main``.
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8000")))

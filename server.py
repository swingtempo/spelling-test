"""Server entrypoint.

Usage::

    python server.py            # starts on http://0.0.0.0:8000
    PORT=8080 python server.py  # custom port

The app preloads the Kokoro (TTS) and Whisper (STT) models in the background
so the first requests are fast, but the HTTP server itself is available
immediately.
"""

from __future__ import annotations

import os
import threading
import time

import uvicorn

from app.config import config
from app.llm_service import llm
from app.stt_service import stt
from app.tts_service import tts


def _warmup() -> None:
    """Load the built-in models in a background thread."""
    cfg = config.get()
    if cfg.stt.provider == "whisper":
        try:
            print(f"[warmup] loading Whisper model '{cfg.stt.whisper.model}' ...")
            stt._ensure_whisper(cfg.stt.whisper.model, cfg.stt.whisper.device,
                               cfg.stt.whisper.compute_type)
            print("[warmup] Whisper ready.")
        except Exception as exc:  # pragma: no cover
            print(f"[warmup] Whisper warmup failed: {exc}")
    if cfg.tts.provider == "kokoro":
        try:
            print(f"[warmup] loading Kokoro model ...")
            tts._ensure_kokoro(cfg.tts.kokoro.model, cfg.tts.kokoro.voices)
            print("[warmup] Kokoro ready.")
        except Exception as exc:  # pragma: no cover
            print(f"[warmup] Kokoro warmup failed: {exc}")


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    cfg = config.get()

    print("=" * 62)
    print("  Spelling Bee Studio")
    print(f"  TTS : {cfg.tts.provider}"
          + (f"  ({cfg.tts.kokoro.voice})" if cfg.tts.provider == "kokoro" else ""))
    print(f"  STT : {cfg.stt.provider}"
          + (f"  ({cfg.stt.whisper.model})" if cfg.stt.provider == "whisper" else ""))
    print(f"  LLM : {'configured -> ' + cfg.llm.model if cfg.llm_configured else 'NOT configured (using CSV + heuristic fallback)'}")
    print(f"  open: http://localhost:{port}")
    print("=" * 62)
    print("Tip: open the gear icon in the UI to configure TTS / STT / LLM.\n")

    threading.Thread(target=_warmup, daemon=True).start()
    kwargs = {}
    # Optional self-hosted HTTPS (needed for remote mic access on a server).
    if os.environ.get("SSL_CERTFILE") and os.environ.get("SSL_KEYFILE"):
        kwargs["ssl_certfile"] = os.environ["SSL_CERTFILE"]
        kwargs["ssl_keyfile"] = os.environ["SSL_KEYFILE"]
        print(f"  using HTTPS (cert: {os.environ['SSL_CERTFILE']})")
    uvicorn.run(f"app.main:app", host=host, port=port,
                log_level="warning", reload=False, **kwargs)


if __name__ == "__main__":
    main()

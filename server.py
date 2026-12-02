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
    resolved = stt._resolve_provider()
    if resolved == "whisper":
        try:
            print(f"[warmup] loading Whisper model '{cfg.stt.whisper.model}' ...")
            stt._ensure_whisper(cfg.stt.whisper.model, cfg.stt.whisper.device,
                               cfg.stt.whisper.compute_type)
            print("[warmup] Whisper ready.")
        except Exception as exc:  # pragma: no cover
            print(f"[warmup] Whisper warmup failed: {exc}")
    elif resolved == "whisper_cpp":
        from app.whisper_cpp_lib import WhisperCppLib, WhisperCppLibUnavailable
        if WhisperCppLib._bridge_path() is not None:
            try:
                from app.whisper_cpp_service import whisper_cpp
                print(f"[warmup] loading whisper.cpp model '{cfg.stt.whisper_cpp.model}' (in-process, stays resident) ...")
                whisper_cpp_lib_warmup(cfg)
                print("[warmup] whisper.cpp ready.")
            except WhisperCppLibUnavailable as exc:
                print(f"[warmup] whisper.cpp (in-process) unavailable ({exc}); will use the CLI binary")
        else:
            print("[warmup] using the whisper.cpp CLI (no bridge built) - no model warmup")
    if cfg.tts.provider == "kokoro":
        try:
            print(f"[warmup] loading Kokoro model ...")
            tts._ensure_kokoro(cfg.tts.kokoro.model, cfg.tts.kokoro.voices)
            print("[warmup] Kokoro ready.")
        except Exception as exc:  # pragma: no cover
            print(f"[warmup] Kokoro warmup failed: {exc}")


def whisper_cpp_lib_warmup(cfg) -> None:
    """Load the whisper.cpp model once (in-process) so the first request is fast."""
    from app.whisper_cpp_lib import whisper_cpp_lib
    from app.whisper_cpp_service import whisper_cpp
    audio = __import__("numpy").zeros(1600, dtype="float32")  # 0.1 s of silence
    whisper_cpp_lib.transcribe(str(whisper_cpp._model_path()), audio, language=cfg.stt.whisper_cpp.language or "en")


def _lan_ip() -> str | None:
    """Best-effort LAN IP so remote users know where to connect."""
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:  # pragma: no cover
        return None


def _ssl_paths() -> tuple[str, str] | None:
    """HTTPS config: SSL_CERTFILE/SSL_KEYFILE env vars win. Otherwise use
    certs/server.crt, generating a self-signed one on the spot if it doesn't
    exist yet (or has expired). Returns None only if generation is impossible."""
    env_cert, env_key = os.environ.get("SSL_CERTFILE"), os.environ.get("SSL_KEYFILE")
    if env_cert and env_key:
        return env_cert, env_key
    auto_cert = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs", "server.crt")
    auto_key = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs", "server.key")
    try:
        import make_cert
        make_cert.ensure()  # idempotent: only (re)generates if missing/expired
    except Exception as exc:
        print(f"[warn] could not generate a self-signed cert ({exc}); serving plain HTTP")
        return None
    if os.path.exists(auto_cert) and os.path.exists(auto_key):
        return auto_cert, auto_key
    return None


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    cfg = config.get()

    print("=" * 62)
    print("  Spelling Bee Studio")
    print(f"  TTS : {cfg.tts.provider}"
          + (f"  ({cfg.tts.kokoro.voice})" if cfg.tts.provider == "kokoro" else ""))
    d = stt.describe()
    print(f"  STT : {d.get('provider', cfg.stt.provider)} -> {d.get('resolved', '')}"
          + (f"  ({d.get('device', '')})" if "device" in d else ""))
    print(f"  LLM : {'configured -> ' + cfg.llm.model if cfg.llm_configured else 'NOT configured (using CSV + heuristic fallback)'}")
    ssl = _ssl_paths()
    scheme = "https" if ssl else "http"
    print(f"  open: {scheme}://localhost:{port}")
    ip = _lan_ip()
    if host == "0.0.0.0" and ip:
        print(f"  remote: {scheme}://{ip}:{port}  (on 'shoryuken-linux')")
        if ssl:
            print("  mic: works on HTTPS - the first visit shows a 'not private' warning;")
            print("       click Advanced -> Proceed once and it's fine.")
        else:
            print("  mic: blocked on plain HTTP - remote users can type their answer,")
            print("       or run `python make_cert.py` once to enable the mic over HTTPS.")
    print("=" * 62)
    print("Tip: open the gear icon in the UI to configure TTS / STT / LLM.\n")

    threading.Thread(target=_warmup, daemon=True).start()
    kwargs = {}
    if ssl:
        kwargs["ssl_certfile"], kwargs["ssl_keyfile"] = ssl
        print(f"  using HTTPS (cert: {ssl[0]})")
    uvicorn.run(f"app.main:app", host=host, port=port,
                log_level="warning", reload=False, **kwargs)


if __name__ == "__main__":
    main()

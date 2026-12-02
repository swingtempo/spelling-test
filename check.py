"""End-to-end self-check for Spelling Bee Studio.

Run this to make sure every back-end is configured and actually works::

    python check.py            # from inside the venv
    venv/bin/python check.py   # or directly

It exercises the full stack the same way the web UI does:

1. **TTS**  -- synthesise a word to audio and confirm it produced real bytes.
2. **STT**  -- transcribe that audio back and confirm it came out recognisable.
3. **LLM**  -- make a trivial chat call (skipped with a warning if not set).

Exit code 0 means TTS + STT work (the app is usable); the LLM is optional.
Exit code 1 means a required back-end failed.
"""

from __future__ import annotations

import sys

from app.config import config
from app.llm_service import llm
from app.stt_service import stt
from app.tts_service import tts

WORD = "consensus"


def _hr() -> None:
    print("-" * 54)


def check_tts() -> bool:
    print(f"TTS   ({config.get().tts.provider}) ...", end=" ", flush=True)
    try:
        audio = tts.synthesize(WORD)
        ok = len(audio) > 4000  # a real clip, not an error stub
        print(("OK  (%d bytes)" % len(audio)) if ok else f"FAIL (only {len(audio)} bytes)")
        return ok
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def check_stt() -> bool:
    print(f"STT   ({config.get().stt.provider}) ...", end=" ", flush=True)
    try:
        audio = tts.synthesize(WORD)
        res = stt.transcribe(audio)
        text = (res.get("text") or "").strip().lower()
        ok = WORD in text or (text and abs(len(text) - len(WORD)) <= 3)
        print(f"{'OK' if ok else 'WARN'}  -> {res.get('text')!r}")
        return ok
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def check_llm() -> bool:
    cfg = config.get()
    print(f"LLM   ({cfg.llm.model or 'not configured'}) ...", end=" ", flush=True)
    if not cfg.llm_configured:
        print("SKIP  (not configured -- app still works via CSV + built-in judge)")
        return True  # optional
    try:
        out = llm._chat([{"role": "user", "content": "Reply with exactly: PONG"}],
                       temperature=0, max_tokens=8)
        ok = bool(out)
        print(f"{'OK' if ok else 'FAIL'}  -> {out!r}" if ok else "FAIL (empty response)")
        return ok
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("Spelling Bee Studio — self-check")
    _hr()
    tts_ok = check_tts()
    stt_ok = check_stt()
    _hr()
    llm_ok = check_llm()
    _hr()

    required = [tts_ok, stt_ok]
    all_ok = all(required)
    print(f"Result: {'PASS — the app is ready to use' if all_ok else 'FAIL — fix the failed back-end(s) above'}")
    print(f"        (LLM {'present' if config.get().llm_configured else 'optional/absent'}; "
          f"it enriches answers but is not required)")
    if all_ok:
        print("        TTS + STT work. The web UI is ready.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

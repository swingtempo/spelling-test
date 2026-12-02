"""Download the model files the app needs.

Run once (inside the virtualenv)::

    python download_models.py

What it fetches:

* **Kokoro TTS**  -- ``model.onnx`` + ``voices-v1.0.bin`` into ``models/kokoro/``
  (the onnx-community canonical export of Kokoro-82M-v1.0, and the official
  combined voices file from the kokoro-onnx releases).
* **Whisper STT** -- the configured faster-whisper model (default ``medium.en``)
  into the Hugging Face cache.

Both are safe to re-run: existing files are skipped.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HF_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
VOICES_URL = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
             "model-files-v1.0/voices-v1.0.bin")


def download_kokoro() -> None:
    print("[1/2] Kokoro TTS -> models/kokoro/")
    out = ROOT / "models" / "kokoro"
    out.mkdir(parents=True, exist_ok=True)

    # model.onnx (325 MB)
    model_dest = out / "model.onnx"
    if not (model_dest.exists() and model_dest.stat().st_size > 1000):
        from huggingface_hub import hf_hub_download
        print("  get   model.onnx (~315 MB) ...")
        p = hf_hub_download(HF_REPO, "onnx/model.onnx", local_dir=str(out))
        Path(p).rename(model_dest)
    else:
        print(f"  skip  model.onnx ({model_dest.stat().st_size / 1e6:.0f} MB)")

    # voices-v1.0.bin (single combined file, 28 MB)
    voices_dest = out / "voices-v1.0.bin"
    if not (voices_dest.exists() and voices_dest.stat().st_size > 1000):
        import requests
        print("  get   voices-v1.0.bin (~28 MB) ...")
        with requests.get(VOICES_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(voices_dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    else:
        print(f"  skip  voices-v1.0.bin")
    print("       Kokoro ready.\n")


def download_whisper(model: str = "medium.en") -> None:
    print(f"[2/2] Whisper STT -> HF cache (model '{model}')")
    from faster_whisper import WhisperModel
    # Instantiating the model triggers a one-time download into the HF cache.
    WhisperModel(model, device="cpu", compute_type="int8")
    print("       Whisper ready.\n")


def main() -> None:
    # Pick up the whisper model name from config if present.
    model = "medium.en"
    cfg_path = ROOT / "config.json"
    if cfg_path.exists():
        import json
        try:
            model = json.loads(cfg_path.read_text()).get("stt", {}).get("whisper", {}).get("model", model)
        except Exception:
            pass
    download_kokoro()
    download_whisper(model)
    print("Done. Start the app with:  python server.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

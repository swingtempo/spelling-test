# 🐝 Spelling Bee Studio

A self-hosted web app for studying and practicing spelling. It plays each word
out loud (high-quality text-to-speech), listens to what **you** say
(speech-to-text), and has an LLM judge your answer and answer questions about
the word (definition, part of speech, language of origin, example sentence).

The word list lives in **`spelling_list.csv`** (353 words across Easy / Average /
Difficult).

---

## What it does

| You | The app |
|-----|---------|
| Pick one or more difficulty levels | Filters the word list (defaults to **all**) |
| Tap **🔊 Listen** | Reads the word aloud with natural, correctly-pronounced English (Kokoro) |
| Tap **🎙 Record** and say/spell the word | Transcribes you (Whisper), then an LLM decides if you got it right and gives feedback |
| Tap **📖 Definition / 🔤 Part of speech / 🌍 Origin / 💬 Example** | Asks the LLM (grounded in the CSV) and explains the word |
| Type any question + **Ask** | Free-form LLM answer about the word |

Everything runs **locally** except the optional LLM, so it works with no API keys.

---

## Quick start

```bash
# 1. Create a virtualenv and install dependencies
python -m venv venv
venv\Scripts\pip install -r requirements.txt        # Windows
#   source venv/bin/activate && pip install -r requirements.txt   # macOS/Linux

# 2. Download the TTS + STT model files (one-time; ~350 MB)
venv\Scripts\python download_models.py

# 3. Run
venv\Scripts\python server.py
#   -> open http://localhost:8000
```

Or just run the launcher — it does **all** of the above in one shot
(venv → deps → models → `config.json` → self-check → run), and it's idempotent:

```bash
./start.sh         # macOS / Linux
start.bat          # Windows
```

To re-verify a setup any time (e.g. after changing config or moving machines):

```bash
venv/bin/python check.py     # TTS + STT required, LLM optional
```

> **Note:** the microphone only works on a *secure* origin. Use
> `http://localhost:8000` (localhost is a secure context). If you open it over a
> LAN IP, the browser will block mic access — see [Deploying to a Linux server](#deploying-to-a-linux-server).

---

## Configuration

Three back-ends are configurable — **TTS**, **STT**, and **LLM** — either by
editing **`config.json`**, through the **⚙️ Settings** panel in the UI (which
persists to `config.json`), or with environment variables.

### Text-to-Speech (read the word aloud)

* **`kokoro`** *(default, built-in)* — the [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
  ONNX model. Kokoro is widely considered the most natural,
  **correctly-pronounced** open-source English TTS, so it is the best default for
  a spelling app. Voices: `af_*`, `am_*`, `bf_*`, `bm_*` (American/British,
  female/male). Default `af_heart`.
* **`openai`** — any OpenAI-compatible server exposing `POST /audio/speech`
  (OpenAI `tts-1`, Groq, etc.). Set `base_url`, `api_key`, `model`, `voice`.

```json
{ "tts": { "provider": "kokoro",
    "kokoro": { "voice": "af_heart" },
    "openai": { "base_url": "https://api.openai.com/v1", "api_key": "sk-...", "model": "tts-1", "voice": "alloy" } } }
```

### Speech-to-Text (hear the learner)

* **`whisper`** *(default, built-in)* — [faster-whisper](https://github.com/Systran/faster-whisper),
  runs on CPU. Default `medium.en` (fast + accurate for short words).
  Use `large-v3-turbo` for the most accurate (slower) results, or `small.en` /
  `base.en` for the fastest.
* **`openai`** — any OpenAI-compatible server exposing `POST /audio/transcriptions`.

```json
{ "stt": { "provider": "whisper",
    "whisper": { "model": "medium.en", "device": "cpu", "compute_type": "int8" },
    "openai": { "base_url": "https://api.openai.com/v1", "api_key": "sk-...", "model": "whisper-1" } } }
```

### LLM (interpret answers + explain words)

Any **OpenAI-compatible** `POST /chat/completions` server — OpenAI, Groq,
Mistral, **Ollama**, vLLM, etc.

```json
{ "llm": { "base_url": "https://api.openai.com/v1", "api_key": "sk-...", "model": "gpt-4o-mini" } }
```

**Ollama example** (no key needed): `base_url` = `http://localhost:11434/v1`,
`model` = `llama3.1`.

> **If no LLM is configured, the app still works:** the curated CSV fields are
> shown directly and a built-in judge compares the transcript to the target word.
> An LLM simply makes the feedback and explanations much richer.

### Environment overrides

`SPSTT_TTS_PROVIDER`, `SPSTT_TTS_VOICE`, `SPSTT_TTS_OPENAI_BASE_URL`,
`SPSTT_TTS_OPENAI_API_KEY`, `SPSTT_TTS_OPENAI_MODEL`, `SPSTT_STT_PROVIDER`,
`SPSTT_WHISPER_MODEL`, `SPSTT_WHISPER_DEVICE`, `SPSTT_STT_OPENAI_BASE_URL`,
`SPSTT_STT_OPENAI_API_KEY`, `SPSTT_STT_OPENAI_MODEL`, `SPSTT_LLM_BASE_URL`,
`SPSTT_LLM_API_KEY`, `SPSTT_LLM_MODEL`, `SPSTT_LLM_TEMPERATURE`.

---

## The word data

`spelling_list.csv` columns: `word`, `category` (Easy/Average/Difficult),
`part_of_speech`, `language_of_origin`, `definition`, `example_sentence`,
`pronunciation` (IPA-ish), `homophone`, `source_page`.

To use your own words, edit `spelling_list.csv` (or point the app at a different
file) and restart.

---

## Deploying to a Linux server

On a fresh box, **`./start.sh` does the entire job** — it creates the venv,
installs dependencies, downloads the ~350 MB of models, creates `config.json`
from the template, runs the self-check, and starts the server. It is idempotent,
so you can re-run it any time. All it needs is `python3` (3.10+).

```bash
git clone <your-repo> && cd <your-repo>
./start.sh
```

**What's required vs. optional on the server:**

| Back-end | Status on a fresh box |
|----------|------------------------|
| TTS (Kokoro) | ✅ works after `download_models.py` |
| STT (Whisper) | ✅ works after `download_models.py` |
| LLM | ⚠️ **you must set it** in `config.json` or the in-app **Settings** panel |

The app is fully usable (listen + say + get a built-in judgment) without the LLM;
the LLM just makes feedback and explanations much richer.

### Mic access over a network (important)

Browsers only expose the microphone on a **secure origin**. `localhost` is always
secure, but a remote IP over plain HTTP is **not** — the **🎙 Record** button will
do nothing there. Pick one:

* **Reverse proxy with TLS** (recommended) — put the app behind Caddy/nginx with
  a real cert, e.g. Caddy:
  ```caddy
  spelling.example.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```
* **Self-signed HTTPS** — `python server.py` reads `SSL_CERTFILE`/`SSL_KEYFILE`
  (see below); the browser will warn once.
* **localhost only** — fine for a single machine, not for remote users.

### GPU (optional, much faster STT)

If the box has an NVIDIA GPU, set in `config.json`:

```json
{ "stt": { "whisper": { "device": "cuda", "compute_type": "float16" } } }
```

(Whisper via faster-whisper then runs on the GPU; Kokoro TTS is fine on CPU.)

### Run as a service (systemd)

`/etc/systemd/system/spellingbee.service`:

```ini
[Unit]
Description=Spelling Bee Studio
After=network.target

[Service]
WorkingDirectory=/opt/spelling-test
ExecStart=/opt/spelling-test/venv/bin/python server.py
Environment=HOST=0.0.0.0 PORT=8000
Restart=on-failure
User=www-data

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now spellingbee
```

`server.py` binds `0.0.0.0:8000` by default; override with `HOST` / `PORT` env vars.
If you use the `SSL_CERTFILE` / `SSL_KEYFILE` env vars, uvicorn serves HTTPS.

---

## Architecture

```
server.py            entrypoint (uvicorn) + model warmup
config.json          live configuration (TTS / STT / LLM)
download_models.py   one-time model downloader
spelling_list.csv    the words
app/
  config.py          config loading (file + env), redaction, persistence
  wordbank.py        load + filter the CSV
  tts_service.py    Kokoro (ONNX) or OpenAI /audio/speech
  stt_service.py    faster-whisper or OpenAI /audio/transcriptions
  llm_service.py    OpenAI-compatible /chat/completions + fallbacks
  main.py           FastAPI app + endpoints
static/              the single-page front-end (vanilla JS)
models/kokoro/       Kokoro model.onnx + voices-v1.0.bin
```

**API**
- `GET /api/health` · `GET /api/categories` · `GET /api/words?categories=a,b` · `GET /api/voices`
- `POST /api/tts` `{word, voice}` → `audio/wav`
- `POST /api/stt` (multipart `file`) → `{text, ...}`
- `POST /api/interpret` `{word, transcript}` → judgment
- `POST /api/ask` `{word, question}` → answer
- `GET /api/config` · `POST /api/config`

---

## Troubleshooting

* **TTS 500 "model not found"** → run `python download_models.py`.
* **First "record" is slow** → the Whisper model loads on first use (warmup
  thread preloads it at startup).
* **No mic in the browser** → open via `localhost` (or HTTPS).
* **Wrong accent/voice** → pick a different Kokoro voice in Settings.
* **Switch to a remote TTS/STT** → set the provider to `openai` in Settings and
  fill in the base URL / key; the built-in model is only used when the
  provider is `kokoro` / `whisper`.

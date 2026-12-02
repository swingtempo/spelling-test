# 🐝 Spelling Bee Studio

A self-hosted web app for studying and practicing spelling. It plays each word
out loud (high-quality text-to-speech), listens to what **you** say
(speech-to-text), and has an LLM judge your answer and answer questions about
the word (definition, part of speech, language of origin, example sentence).

The word list lives in **`spelling_list.csv`** (353 words across Easy / Average /
Difficult).

## Screenshots

| Main view | Settings |
|-----------|---------|
| ![Main view](docs/screenshots/main.png) | ![Settings](docs/screenshots/settings.png) |

* **Main view** — pick a difficulty, hear the word (the card deliberately stays
  blank until you're judged), then talk / type your answer or a question.
* **Settings** — configure TTS / STT / LLM back-ends right from the UI.

---

## What it does

| You | The app |
|-----|---------|
| Pick one or more difficulty levels | Filters the word list (defaults to **all**) |
| Tap **🔊 Listen** | Reads the word aloud with natural, correctly-pronounced English (Kokoro) |
| Tap **🎙 Talk** and say/spell the word | Transcribes you (Whisper), then an LLM decides if you got it right and gives feedback — spoken aloud |
| **Type** your spelling, **or a question**, + **Send** | Works everywhere — including remote, plain-HTTP browsers that can't access the mic. While any audio plays the button becomes **⏹ Stop** |
| Tap **📖 Definition / 🔤 Part of speech / 🌍 Origin / 💬 Example sentence** | The LLM answers and the app **reads the answer out loud** (TTS only — no text on screen, so the spelling is never revealed) |

Everything runs **locally** except the optional LLM, so it works with no API keys.

> **Speech-only answers by design:** every answer to a word question (definition,
> part of speech, origin, example, or any free-form question) is *spoken*
> rather than shown. The learner relies on their ears, so the spelling is never
> leaked on screen.

---

## How a session works

Built for **kids' spelling-bee practice**: the screen never shows the answer —
everything the app teaches comes out of the speaker.

1. **Listen** — the app reads the word (or you tap 🔊 again to replay it).
2. **Say it** — tap **🎙 Talk**, say the word, spell it letter by letter, then
   say it again. The app stops listening automatically when you stop talking,
   transcribes you, and judges the spelling.
3. **Get feedback** — the verdict (correct / not quite + why) is shown *and*
   spoken. While any audio plays, **Send** becomes **⏹ Stop**.
4. **Learn** — tap a chip (Definition / Part of speech / Origin / Example
   sentence) or just *ask* by voice or type ("what's the definition?", "is
   this a noun?") — the answer is spoken by TTS only, never written on screen.

No mic? Type the word, the spelling, or a question into the input and hit
**Send** — the same judging/answering pipeline runs.

---

## Quick start

```bash
# 1. Create a virtualenv and install dependencies
python -m venv venv
venv\Scripts\pip install -r requirements.txt        # Windows
#   source venv/bin/activate && pip install -r requirements.txt   # macOS/Linux

# 2. Download the TTS + STT model files (one-time; ~350 MB)
venv\Scripts\python download_models.py

# 3. Create the self-signed TLS certificate (one-time; enables the mic remotely)
venv\Scripts\python make_cert.py

# 4. Run
venv\Scripts\python server.py
#   -> open https://localhost:8000   (browsers warn once: click Advanced -> Proceed)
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

> **Note:** the microphone only works on a *secure* origin. With the
> self-signed certificate the server serves **HTTPS** automatically, so the mic
> works on `localhost` *and* for remote users (one "not private" warning on
> first visit; remote users without HTTPS can **type** their answer instead) —
> see [Running remotely](#running-remotely-self-signed-https--the-default-no-extra-work).
>
> The word card shows **only the word** (blanks to fill). Part of speech and
> pronunciation are *not* shown up front — tap the **🔤 Part of speech** chip
> (or ask in the type box / say it out loud) and the app will *read* the answer
> to you; it is never written on screen.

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
* **`espeak`** — the [espeak-ng](https://github.com/espeak-ng/espeak-ng) engine, shipped
  with the [espeakng-loader](https://pypi.org/project/espeakng-loader/) package (no
  separate install). Robotic (formant synthesizer, not a neural voice). The app's
  **🐜 espeak** button forces this engine so you can hear *espeak's own reading* of
  the word — useful as a second opinion when Kokoro (the default) mangles a word.

  espeak can also be given a word's phoneme string (its `[[...]]` / `phoneme_text`
  input), but that mode reads the phonemes **one at a time** like a drilling tool, so
  the app deliberately does *not* use it for "listen to the word" — a word comes out
  sounding like letters read out loud. Plain-text espeak says the whole word.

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

Word questions (the Definition / Part of speech / Origin / Example sentence
chips, voice questions, and typed questions) are **all** routed to the LLM,
which is given the curated CSV row with hard rules: if the question asks for
the definition, part of speech, language of origin, or example sentence, the
model must reply with that value **verbatim** — never from its own knowledge
and never rephrased. Thinking / chain-of-thought is explicitly disabled
(`reasoning_effort: "none"`, `thinking: {"type": "disabled"}` plus prompt
instructions) so answers come back directly.

```json
{ "llm": { "base_url": "https://api.openai.com/v1", "api_key": "sk-...", "model": "gpt-4o-mini" } }
```

**Ollama example** (no key needed): `base_url` = `http://localhost:11434/v1`,
`model` = `llama3.1`.

> **If no LLM is configured, the app still works:** the curated definition is
> read directly from the CSV and a built-in judge compares the transcript to
> the target word. An LLM simply makes the feedback and explanations much richer.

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
installs dependencies, downloads the ~350 MB of models, generates the
self-signed certificate, creates `config.json` from the template, runs the
self-check, and starts the server (which serves **HTTPS** automatically). It is
idempotent, so you can re-run it any time. All it needs is `python3` (3.10+).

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

### Running remotely (self-signed HTTPS — the default, no extra work)

The launcher (`./start.sh` / `start.bat`) runs `python make_cert.py`, and the
server **also generates the cert itself at startup if it doesn't exist**
(and regenerates it if it ever expires) — so the app serves
`https://0.0.0.0:8000` with zero certificate configuration.

The cert covers `localhost`, `127.0.0.1`, the machine's hostname and FQDN,
`*.local`, `*.localdomain`, `*.lan`, and the machine's current LAN IP, valid
for 10 years — so `localhost`, `shoryuken-linux`, `shoryuken-linux.local`,
and the LAN IP all validate. (No cert can cover *every* possible name; if you
need an extra one: `python make_cert.py somename`, and `--force` regenerates
after a LAN-IP change.)

On first visit, the browser shows a **"Your connection is not private"** warning
(self-signed = not a public CA). Click **Advanced → Proceed** **once** and the
site is remembered as trusted. Because the origin is now HTTPS, **the mic works
on every device on your network**.

**If you'd rather not do HTTPS at all:** plain HTTP still works for everything
except the mic — remote users can **type** their answer instead (same judging
pipeline).

> This app has **no authentication** — keep it on a trusted network.

<details><summary><b>Alternative: a real certificate (only if you want zero warnings)</b></summary>

* **Reverse proxy with TLS** — put the app behind Caddy/nginx with a real cert:
  ```caddy
  spelling.example.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```
* **Env override** — `SSL_CERTFILE`/`SSL_KEYFILE` always take precedence over
  the auto-detected `certs/server.crt`.
</details>

### GPU (optional, much faster STT)

**NVIDIA GPU** — set in `config.json` (or it happens automatically with `device: "auto"`):

```json
{ "stt": { "whisper": { "device": "cuda", "compute_type": "float16" } } }
```

(Whisper via faster-whisper then runs on the GPU; Kokoro TTS is fine on CPU.)

**AMD / Intel GPU (e.g. a Radeon RX 9070)** — CUDA doesn't apply, so use the
**whisper.cpp** backend, which can run on the GPU via **Vulkan** (or on the CPU):

1. `./start.sh` already builds whisper.cpp with `-DGGML_VULKAN=1` and fetches the
   `ggml-medium.en.bin` model into `models/whisper_cpp/` (best-effort; needs
   `cmake` + a C++ compiler). There's also a ready-made Docker image:
   `ghcr.io/ggml-org/whisper.cpp:main-vulkan`.
2. Set the STT provider to `whisper_cpp`:
   ```json
   { "stt": { "provider": "whisper_cpp" } }
   ```
   It runs whisper.cpp on the Vulkan GPU when available and automatically
   falls back to CPU (or to faster-whisper) if the build is missing, so the app
   never breaks. Check the device it's using at `GET /api/health`.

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
The server auto-detects `certs/server.crt` (generated by `make_cert.py`, which
the launcher runs) and serves HTTPS; `SSL_CERTFILE` / `SSL_KEYFILE` env vars
override the auto-detected cert if you want a different one.

---

## Architecture

```
server.py            entrypoint (uvicorn) + model warmup + auto-HTTPS
certs/               self-signed cert (generated by make_cert.py)
config.json          live configuration (TTS / STT / LLM)
download_models.py   one-time model downloader
make_cert.py         one-time self-signed TLS certificate (10-year validity)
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
* **No mic in the browser** → open via `localhost` (or HTTPS), or **type** the
  answer instead (works on any origin).
* **"Your connection is not private"** on first visit → that's the self-signed
  cert doing its job; click **Advanced → Proceed** once and the browser
  remembers the site as trusted.
* **Cert expired / machine's IP changed** → `python make_cert.py --force`.
* **Wrong accent/voice** → pick a different Kokoro voice in Settings.
* **Switch to a remote TTS/STT** → set the provider to `openai` in Settings and
  fill in the base URL / key; the built-in model is only used when the
  provider is `kokoro` / `whisper`.

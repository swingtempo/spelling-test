/* Spelling Bee Studio — client. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  categories: [],          // [{name, count}]
  selected: new Set(),     // selected category names
  words: [],               // all words (filtered set)
  order: [],               // shuffled indices into words
  used: new Set(),         // word indices already seen this round (no repeats until all are used)
  pos: 0,
  score: { correct: 0, incorrect: 0, total: 0 },
  history: [],
  voices: [],
  currentWord: null,
  revealed: false,
  recorder: null,
  stream: null,
  chunks: [],
  monitor: null,          // {cancel()} voice-activity monitor
  sawSpeech: false,      // did we detect speech during the last recording
  monitored: false,       // a monitor is/was actually running
  quiz: null,             // pending quiz question type awaiting the user's answer
  quizN: 0,               // round-robin counter for quiz questions
};

const audioEl = new Audio();

/* ------------------------------------------------------------------ helpers */
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const ct = res.headers.get("content-type") || "";
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return ct.includes("application/json") ? res.json() : res.blob();
}

function playBlob(blob) {
  const url = URL.createObjectURL(blob);
  audioEl.src = url;
  audioEl.play().catch(() => {});
  audioEl.onended = () => URL.revokeObjectURL(url);
}

// Stop whatever is playing; the button is only enabled while audio plays.
function stopAudio() {
  if (!audioEl.paused) audioEl.pause();
}

// The Send button doubles as Stop: while audio plays it flips to "⏹ Stop".
function setSendMode(playing) {
  const btn = $("#typeBtn");
  btn.textContent = playing ? "⏹ Stop" : "Send";
}
audioEl.addEventListener("play", () => setSendMode(true));
audioEl.addEventListener("pause", () => setSendMode(false));
audioEl.addEventListener("ended", () => setSendMode(false));

async function tts(text, voice, provider) {
  const body = { word: "", text, voice: voice || currentVoice() };
  if (provider) body.provider = provider;  // override the configured engine
  const blob = await api("/api/tts", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  return blob;
}

function currentVoice() { return $("#voiceSelect").value || "am_michael"; }

/* --------------------------------------------------------------- difficulty */
function renderDifficulty() {
  const box = $("#difficulty");
  box.innerHTML = "";
  state.categories.forEach((c) => {
    const el = document.createElement("div");
    el.className = "chip" + (state.selected.has(c.name) ? " active" : "");
    el.innerHTML = `<span>${c.name}</span><span class="count">${c.count}</span>`;
    el.onclick = () => {
      if (state.selected.has(c.name)) state.selected.delete(c.name);
      else state.selected.add(c.name);
      if (state.selected.size === 0) state.selected.add(c.name); // keep at least one
      renderDifficulty();
      reloadWords();
    };
    box.appendChild(el);
  });
}

async function reloadWords() {
  const cats = Array.from(state.selected);
  const data = await api("/api/words?categories=" + encodeURIComponent(cats.join(",")));
  state.words = data.words;
  // Default: words are picked in random order (the Shuffle button re-shuffles).
  state.order = state.words.map((_, i) => i);
  shuffleInPlace(state.order);
  state.used = new Set();
  state.pos = 0;
  showWord(true);  // auto-play the first word on load / when difficulty changes
}

/* ------------------------------------------------------------------ word ui */

function showWord(autoPlay = false) {
  if (!state.words.length) {
    $("#wordDisplay").textContent = "No words selected";
    return;
  }
  const w = state.words[state.order[state.pos]];
  state.currentWord = w;
  state.revealed = false;
  $("#wordCategory").textContent = w.category;
  $("#wordCategory").className = "badge " + w.category;
  // No placeholder letters: the word's length must not be hinted at. The
  // learner hears the word (TTS); the display stays blank until revealed.
  $("#wordDisplay").textContent = "";
  $("#wordDisplay").classList.remove("revealed");
  clearAnswerResult();
  clearAskResult();
  updateProgress();
  if (autoPlay) listenWord();  // always hear the word on boot / navigation
}

function updateProgress() {
  const total = state.words.length || 0;
  const cur = state.pos + 1;
  $("#progressText").textContent = `Word ${cur} of ${total}`;
  $("#scoreText").textContent = `✓ ${state.score.correct}   ✗ ${state.score.incorrect}`;
}

function revealSpelling() {
  const w = state.currentWord;
  if (!w) return;
  state.revealed = true;
  const el = $("#wordDisplay");
  el.textContent = w.word;
  el.classList.add("revealed");
}

async function listenWord() {
  const w = state.currentWord;
  if (!w) return;
  const btn = $("#listenBtn");
  btn.disabled = true; btn.textContent = "🎧 Playing…";
  try {
    // Read the word inside a short sentence frame so the TTS gives it a
    // natural, unhurried delivery instead of a flat "headword" reading.
    playBlob(await tts(`The word is: ${w.word}`, currentVoice()));
  } catch (e) {
    alert("Could not generate audio: " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "🔊 Listen to the word";
  }
}

// A second opinion on the same word, from the espeak-ng engine: robotic,
// but its own dictionary reading — useful when the main voice mangles a word.
async function listenEspeak() {
  const w = state.currentWord;
  if (!w) return;
  const btn = $("#espeakBtn");
  btn.disabled = true; btn.textContent = "🐜 Playing…";
  try {
    playBlob(await tts(w.word, currentVoice(), "espeak"));
  } catch (e) {
    alert("Could not generate espeak audio: " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "🐜 Listen to espeak pronunciation";
  }
}

/* ------------------------------------------------------------------ record */
function pickMime() {
  const list = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  for (const t of list) if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t)) return t;
  return "";
}

function setRecNotice(msg) {
  $("#recStatus").classList.remove("hidden");
  $("#recText").textContent = msg;
  const input = $("#typeInput");
  if (input) input.focus();
}

async function toggleRecord() {
  if (state.recorder && state.recorder.state === "recording") { stopRecording(); return; }
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setRecNotice("Microphone is blocked on this origin (remote + plain HTTP) — type the word instead.");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    setRecNotice("Microphone access denied — type the word instead.");
    return;
  }
  const mime = pickMime();
  state.recorder = new MediaRecorder(state.stream, mime ? { mimeType: mime } : undefined);
  state.chunks = [];
  state.sawSpeech = false;
  state.monitored = false;
  state.recorder.ondataavailable = (e) => { if (e.data.size) state.chunks.push(e.data); };
  state.recorder.onstop = handleRecordingDone;
  state.recorder.start();
  startVoiceMonitor();  // auto-stop when the user stops speaking

  $("#recordBtn").textContent = "⏹ Stop";
  $("#recordBtn").classList.add("recording");
  $("#recStatus").classList.remove("hidden");
  $("#recText").textContent = "Listening… I'll stop when you finish";
  setAnswerBusy("Listening… talk when you're ready, then just stop talking");
}

function stopRecording() {
  if (state.monitor) { state.monitor.cancel(); state.monitor = null; }
  if (state.recorder && state.recorder.state === "recording") state.recorder.stop();
  $("#recordBtn").textContent = "🎙 Talk";
  $("#recordBtn").classList.remove("recording");
  const bar = $("#levelFill"); if (bar) bar.style.width = "0%";
}

/* Voice-activity endpointing: watch the mic level and auto-stop once the user
   has been quiet for a beat AFTER speaking. Silence before speech never stops
   the recording — the user may pause to think as long as they like. */
function startVoiceMonitor() {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC || !state.stream) return;
  let ctx;
  try { ctx = new AC(); } catch (_) { return; }
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  try { ctx.createMediaStreamSource(state.stream).connect(analyser); } catch (_) { return; }
  const data = new Uint8Array(analyser.fftSize);
  const THRESH = 0.06;      // speech-detection threshold (peak, 0..1)
  const SILENCE_MS = 2000;  // stop after this much quiet following speech
  let lastSpeech = 0, seen = false, timer = 0;
  const tick = () => {
    analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) { const x = Math.abs(data[i] - 128) / 128; if (x > peak) peak = x; }
    const bar = $("#levelFill");
    if (bar) bar.style.width = Math.min(100, peak * 190) + "%";
    const now = performance.now();
    if (peak > THRESH) { lastSpeech = now; seen = true; }
    state.sawSpeech = seen;
    // No pre-speech timeout and no length cap: leading silence (thinking) is
    // fine. Only endpointing after speech, or a manual stop, ends the take.
    if (seen && now - lastSpeech > SILENCE_MS) return stopRecording();
  };
  timer = setInterval(tick, 70);
  const cancel = () => { clearInterval(timer); try { ctx.close(); } catch (_) {} };
  state.monitor = { cancel };
  state.monitored = true;
}

async function handleRecordingDone() {
  const noSpeech = state.monitored && state.sawSpeech === false;
  state.sawSpeech = false;
  const blob = new Blob(state.chunks, { type: state.recorder.mimeType || "audio/webm" });
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.recorder = null;
  $("#recStatus").classList.add("hidden");
  const bar = $("#levelFill"); if (bar) bar.style.width = "0%";
  if (noSpeech) { setAnswerBusy("I didn't catch any speech — tap and try again."); clearAnswerResult(); return; }
  if (blob.size < 800) { setAnswerBusy("No audio captured — try again."); clearAnswerResult(); return; }
  setAnswerBusy("Transcribing what you said…");
  try {
    const fd = new FormData();
    fd.append("file", blob, "recording.webm");
    const sttRes = await api("/api/stt", { method: "POST", body: fd });
    await routeVoice((sttRes.text || "").trim(), blob);
  } catch (e) {
    setAnswerBusy("Could not transcribe: " + e.message);
  }
}

/* Route free speech: a command, an answer, or a question. The user can talk to
   the app instead of typing: "repeat", "part of speech", "example sentence", or
   simply give the spelling (word, spelling, word). */
async function routeVoice(transcript, blob = null) {
  const t = (transcript || "").toLowerCase().trim();
  const w = state.currentWord;
  if (!w) return;
  // The "Transcribing…" status lived in the answer card; the branches below
  // update the ask card or play audio — clear it so no spinner is left behind.
  clearAnswerResult();

  // Stop playback on request.
  if (t && /\b(stop|quiet|be quiet|shut up|hush)\b/.test(t)) { audioEl.pause(); setAnswerBusy("Stopped."); return; }

  // 0. If the app just asked a quiz question, this utterance is the answer.
  if (state.quiz) {
    if (!t) { state.quiz = null; setAnswerBusy("I didn't catch that — quiz cancelled."); return; }
    if (/\b(skip|never ?mind|cancel|forget it|next|move on|no thanks)\b/.test(t)) { state.quiz = null; setAnswerBusy("Quiz skipped."); return; }
    judgeQuiz(t);
    return;
  }

  if (!t) { setAnswerBusy("I didn't catch that — try again."); return; }

  // 1. Explicit commands (checked before answer/question so they take priority).
  if (/\b(quiz|quiz me|test me|ask me a question|ask me one|pop quiz)\b/.test(t)) { startQuiz(); return; }
  if (/\b(repeat|again|say it again|say again|play again|read it again|do it again)\b/.test(t)) {
    await listenWord(); // the button itself shows "🎧 Playing…" — no sticky card status
    return;
  }
  if (/\b(next|next word|skip|move on|new word)\b/.test(t)) { nextWord(); return; }
  if (/\bdefinition\b|what does \w+ mean|what's the definition|the meaning/.test(t)) { await speakAnswer("definition"); return; }
  if (/part of speech|\b(noun|verb|adjective|adverb)\b/.test(t)) { await speakAnswer("part_of_speech"); return; }
  if (/\borigin\b|etymology|where does it come from|what (language|word) (is|does|came)|from what language|language of origin/.test(t)) { await speakAnswer("language_of_origin"); return; }
  if (/\bexample\b|example sentence|sentence using|use it in a sentence|show me a sentence/.test(t)) { await speakAnswer("example_sentence"); return; }
  if (/\b(spell(ing)?|spelling|how do (you|ya) spell|reveal|show (me )?the spelling)\b/.test(t)) {
    revealSpelling();
    setAnswerBusy("Here's the spelling — playing it slowly…");
    try {
      const audio = await tts(w.word, currentVoice());
      const url = URL.createObjectURL(audio);
      audioEl.src = url;
      audioEl.onended = () => { URL.revokeObjectURL(url); clearAnswerResult(); };
      audioEl.play().catch(() => {});
    } catch (_) {
      clearAnswerResult();
    }
    return;
  }

  // 2. An answer: they said the target word, or spelled a run of letters
  //    (protocol: word, spelling, word). Checked BEFORE the question check, because
  //    Whisper routinely collapses a run of single letters back into real words
  //    that happen to be question words ("a r e" -> "are", "w a s" -> "was",
  //    "i s" -> "is", "d o" -> "do", "c a n" -> "can", "w h a t" -> "what").
  const isAnswerLike = t.includes(w.word) || looksLikeSpelling(t, w.word);
  if (isAnswerLike && !readsLikeQuestion(t, w.word)) {
    await judgeAnswer(transcript, { label: "Heard", blob });
    return;
  }

  // 3. If it reads like a question, treat it as one (this also catches real
  //    questions that happen to mention the target word, e.g. "is vigilant a noun?").
  if (/\b(what|why|how|when|where|which|can|could|would|should|is|are|am|was|were|do|does|did|explain|define|meaning|tell me)\b/.test(t)) {
    await askFreeText(transcript);
    return;
  }

  // 4. Spelling-like utterance that still snuck a mangled question word in —
  //    judge it anyway; it's almost certainly an attempted spelling.
  if (isAnswerLike) {
    await judgeAnswer(transcript, { label: "Heard", blob });
    return;
  }

  // 5. Anything else is a free-form question — answer it and say it out loud.
  await askFreeText(transcript);
}

/* A transcript that contains the target word is a spelling answer UNLESS it
   reads like a real question: an explicit "?" with other content in it, three
   or more extra content words (a spelling only adds the word itself, maybe once
   more), or a distinctive question phrase. Weak single words like
   is/do/are/was/what alone do NOT count — Whisper routinely folds a run of
   single letters back into exactly those words, so they must not turn a
   spelling into a question. */
function readsLikeQuestion(t, w) {
  const extras = (t.match(/[a-z']+/g) || []).filter((x) => x !== w);
  if (/\?/.test(t)) return extras.length >= 1;
  const contentWords = extras.filter((x) => x.length > 1).length;
  if (contentWords >= 3) return true;
  return /\b(what does|what's the|how do you|why|when|where|which|explain|define|tell me|meaning of)\b/.test(t);
}

/* A pure run of single letters (with or without the word) looks like a spelling. */
function looksLikeSpelling(t, w) {
  const rem = t.split(w.word).join(" ");
  const tokens = rem.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return true; // just the word itself
  const single = tokens.filter((x) => /^[a-z]$/.test(x)).length;
  return tokens.length >= 3 && single / tokens.length > 0.6;
}

/* Answer a question by SPEECH only — the answer is TTS-only, nothing is
   shown on screen, so the spelling is never revealed (the user relies on their ears). */
async function speakAnswer(q) {
  if (!state.currentWord) return;
  clearAskResult();
  try {
    const res = await api("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word: state.currentWord.word, question: q }),
    });
    await tts(res.answer, currentVoice()).then(playBlob).catch(() => {});
  } catch (_) { /* speech-only: stay silent on failure */ }
}

/* ---------------------------------------------------------------- quiz mode
   The app asks a question about the word (spoken, answer kept off screen),
   and the user's next input is judged against the curated CSV. */
function quizQuestion(kind, w) {
  return kind === "part_of_speech"
    ? `What part of speech is ${w.word}?`
    : `What language does ${w.word} come from?`;
}

async function startQuiz() {
  const w = state.currentWord;
  if (!w) return;
  const kinds = [];
  if (w.part_of_speech) kinds.push("part_of_speech");
  if (w.language_of_origin) kinds.push("language_of_origin");
  if (!kinds.length) { setAnswerBusy("I don't have quiz facts for this word."); return; }
  const kind = kinds[state.quizN % kinds.length];
  state.quizN++;
  state.quiz = kind;
  const el = $("#answerResult");
  el.classList.remove("hidden");
  el.innerHTML = `<div class="verdict unknown" style="margin:0">
    <div class="verdict-top"><span class="verdict-icon">🎲</span><span class="verdict-title">Quiz</span></div>
    <p class="verdict-feedback">I asked a question — record and answer it (or say “skip”).</p>
  </div>`;
  await tts(quizQuestion(kind, w), currentVoice()).then(playBlob).catch(() => {});
}

function judgeQuiz(text) {
  const kind = state.quiz;
  state.quiz = null;
  const w = state.currentWord;
  if (!w) return;
  const t = (text || "").toLowerCase();
  let correct = false, reveal = "";
  if (kind === "part_of_speech") {
    const pos = (w.part_of_speech || "").toLowerCase();
    correct = !!pos && t.includes(pos);
    const article = /^[aeiou]/.test(pos) ? "an" : "a";
    reveal = `it's ${article} ${pos}`;
  } else {
    const lang = (w.language_of_origin || "").toLowerCase();
    correct = !!lang && t.includes(lang);
    reveal = `it comes from ${w.language_of_origin}`;
  }
  const msg = correct ? "Correct!" : `Not quite — ${reveal}.`;
  const el = $("#answerResult");
  el.classList.remove("hidden");
  el.innerHTML = `<div class="verdict ${correct ? "correct" : "incorrect"}" style="margin:0">
    <div class="verdict-top">
      <span class="verdict-icon">${correct ? "✅" : "❌"}</span>
      <span class="verdict-title">${correct ? "Correct!" : "Not quite"}</span>
    </div>
    <p class="verdict-feedback">${escapeHtml(correct ? "Nice — you've got it." : `The answer: ${reveal}.`)} <span class="verdict-sub" style="display:inline">(heard: “${escapeHtml(text)}”)</span></p>
  </div>`;
  tts(msg, currentVoice()).then(playBlob).catch(() => {});
}

/* Answer a free-form question — TTS-only, nothing shown on screen. */
async function askFreeText(text) {
  if (!text || !state.currentWord) return;
  clearAskResult();
  try {
    const res = await api("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word: state.currentWord.word, question: "free", question_text: text }),
    });
    await tts(res.answer, currentVoice()).then(playBlob).catch(() => {});
  } catch (_) { /* speech-only: stay silent on failure */ }
}

/* Shared verdict pipeline — also used for typed answers (remote, no-mic). */
async function judgeAnswer(transcript, { label = "Heard", blob = null } = {}) {
  clearAnswerResult();
  setAnswerBusy("Judging your answer…");
  try {
    const wrap = state.answerSlot;
    const verdictBox = document.createElement("div");
    verdictBox.className = "answer-result";
    verdictBox.innerHTML = `
      <div class="transcript-chip">
        <span class="play" title="Play the word" data-play>▶</span>
        <span><b>${label}:</b> ${escapeHtml(transcript || "(empty)")}</span>
      </div>
      <div class="verdict-wrap"></div>`;
    wrap.innerHTML = "";
    wrap.appendChild(verdictBox);
    wrap.classList.remove("hidden");
    wrap.querySelector("[data-play]").onclick = blob
      ? () => playBlob(blob)
      : () => tts(state.currentWord.word, currentVoice()).then(playBlob).catch(() => {});

    // Interpret via LLM / heuristic
    const res = await api("/api/interpret", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word: state.currentWord.word, transcript }),
    });
    renderVerdict(wrap, res, blob);
  } catch (e) {
    setAnswerBusy("Answer failed: " + e.message);
  }
}

/* Classify a line of text (typed or spoken) as an ask request: one of the
   chip questions, "free" for any other question-like line, or null. */
function classifyQuestion(t) {
  if (/\bdefinition\b|what does \w+ mean|what's the definition|the meaning/.test(t)) return "definition";
  if (/part of speech|\b(noun|verb|adjective|adverb)\b/.test(t)) return "part_of_speech";
  if (/\borigin\b|etymology|where does it come from|what (language|word) (is|does|came)|from what language|language of origin/.test(t)) return "language_of_origin";
  if (/\bexample\b|example sentence|sentence using|use it in a sentence|show me a sentence/.test(t)) return "example_sentence";
  if (/\b(what|why|how|when|where|which|can|could|would|should|is|are|am|was|were|do|does|did|explain|define|meaning|tell me)\b/.test(t)) return "free";
  return null;
}

function submitTyped() {
  // While audio is playing the button is "Stop" — tap it to stop instead of sending.
  if (!audioEl.paused) { stopAudio(); return; }
  const input = $("#typeInput");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  if (state.quiz) { judgeQuiz(text); return; }  // a pending quiz question gets the typed answer
  // A typed question ("what's the definition", "is this a noun?") routes to the
  // same TTS-only ask path as voice; everything else is judged as an answer.
  // Guard: a real question is multi-word or ends in "?" — a single bare word
  // (even one that matches a keyword, e.g. typing the word "does") stays an answer.
  const t = text.toLowerCase();
  const q = classifyQuestion(t);
  const isQuestion = q && (t.includes("?") || t.split(/\s+/).length >= 2);
  if (isQuestion && q !== "free") { speakAnswer(q); return; }
  if (isQuestion && q === "free" && !(state.currentWord && (t.includes(state.currentWord.word) || looksLikeSpelling(t, state.currentWord)))) {
    askFreeText(text); return;
  }
  judgeAnswer(text, { label: "Typed" });
}

function renderVerdict(wrap, res) {
  const v = wrap.querySelector(".verdict-wrap");
  const kind = res.correct === true ? "correct" : res.correct === false ? "incorrect" : "unknown";
  const icon = res.correct === true ? "✅" : res.correct === false ? "❌" : "❔";
  const title = res.correct === true ? "Correct!" : res.correct === false ? "Not quite" : "Uncertain";
  v.innerHTML = `
    <div class="verdict ${kind}">
      <div class="verdict-top">
        <span class="verdict-icon">${icon}</span>
        <span class="verdict-title">${title}</span>
      </div>
      <p class="verdict-feedback">${escapeHtml(res.feedback || "")}</p>
      ${res.spelled_as ? `<div class="verdict-sub">Spelled as: <b>${escapeHtml(res.spelled_as)}</b></div>` : ""}
      ${res.answered_question ? `<div class="verdict-sub">Your question: <b>${escapeHtml(res.answered_question)}</b></div>` : ""}
      ${res.issues && res.issues !== "none" ? `<div class="verdict-sub">${escapeHtml(res.issues)}</div>` : ""}
      ${res.heard_as ? `<div class="verdict-sub">Heard as: “${escapeHtml(res.heard_as)}” · confidence ${Math.round((res.confidence || 0) * 100)}% · ${escapeHtml(res.backend)}</div>` : ""}
      <div class="verdict-actions">
        <button class="btn small" data-retry>🔁 Try again</button>
        <button class="btn ghost small" data-reveal>👁 Reveal spelling</button>
        <button class="btn primary small" data-next>Next word ›</button>
      </div>
    </div>`;
  // record outcome in score / log
  if (res.correct === true) { state.score.correct++; logWord("ok"); }
  else if (res.correct === false) { state.score.incorrect++; logWord("bad"); }
  else { logWord("skip"); }
  updateProgress();
  v.querySelector("[data-retry]").onclick = () => { clearAnswerResult(); };
  v.querySelector("[data-reveal]").onclick = revealSpelling;
  v.querySelector("[data-next]").onclick = nextWord;

  // Say the win out loud, not just show it: a learner relying on their ears
  // needs to HEAR that they got it right (the box alone is easy to miss).
  // If they also asked a question mid-spelling, speak that curated answer in
  // the SAME utterance (the app has one shared audio element, so two
  // concurrent play() calls would collide).
  if (res.correct === true) {
    const w = state.currentWord;
    const lines = [`Correct! You spelled ${w ? w.word : "it"} right.`];
    if (res.answered_question) lines.push(String(res.answered_question));
    tts(lines.join(" "), currentVoice()).then(playBlob).catch(() => {});
  } else if (res.answered_question) {
    tts(String(res.answered_question), currentVoice()).then(playBlob).catch(() => {});
  }
}

function setAnswerBusy(text) {
  clearAnswerResult();
  const wrap = state.answerSlot;
  wrap.innerHTML = `<div class="transcript-chip"><span class="spinner"></span> ${escapeHtml(text)}</div>`;
  wrap.classList.remove("hidden");
}
function clearAnswerResult() {
  state.answerSlot = $("#answerResult");
  state.answerSlot.innerHTML = "";
  state.answerSlot.classList.add("hidden");
}

/* ------------------------------------------------------------------ ask */
function clearAskResult() {
  $$(".ask-chip").forEach((c) => c.classList.remove("active"));
}

/* ------------------------------------------------------------------ history */
function logWord(kind) {
  const w = state.currentWord;
  if (!w) return;
  state.history.unshift({ word: w.word, cat: w.category, kind });
  renderHistory();
}

function renderHistory() {
  const el = $("#history");
  if (!state.history.length) { el.innerHTML = `<p class="muted">No words practiced yet.</p>`; return; }
  el.innerHTML = "";
  state.history.forEach((h) => {
    const div = document.createElement("div");
    div.className = "h-item " + (h.kind === "ok" ? "ok" : h.kind === "bad" ? "bad" : "skip");
    const mark = h.kind === "ok" ? "✓" : h.kind === "bad" ? "✗" : "·";
    div.innerHTML = `<span class="h-state">${mark}</span><span class="h-word">${escapeHtml(h.word)}</span><span class="h-cat">${h.cat}</span>`;
    el.appendChild(div);
  });
}

/* ------------------------------------------------------------------ config */
function openConfig() {
  loadConfigForm();
  $("#configModal").classList.remove("hidden");
}
function closeConfig() { $("#configModal").classList.add("hidden"); }

function f(label, name, value, opts = {}) {
  const v = value == null ? "" : value;
  const inputType = opts.type || "text";
  const extra = [`type="${inputType}"`];
  if (opts.placeholder) extra.push(`placeholder="${escapeAttr(opts.placeholder)}"`);
  if (opts.min != null) extra.push(`min="${opts.min}"`);
  if (opts.max != null) extra.push(`max="${opts.max}"`);
  if (opts.step) extra.push(`step="${opts.step}"`);
  const cls = opts.full ? "field full" : "field";
  return `<div class="${cls}">
    <label>${label}</label>
    <input name="${name}" ${extra.join(" ")} value="${escapeAttr(v)}" />
  </div>`;
}
function s(label, name, value, options) {
  return `<div class="field">
    <label>${label}</label>
    <select name="${name}">${options.map((o) => {
      const [val, lab] = Array.isArray(o) ? o : [o, o];
      return `<option value="${escapeAttr(val)}" ${val === value ? "selected" : ""}>${escapeAttr(lab)}</option>`;
    }).join("")}</select>
  </div>`;
}

function devicesSection(d) {
  if (!d) return "";
  const svcRow = (key, label) => {
    const s = d.services[key] || {};
    const dev = s.device === "gpu" ? "🟢 GPU" : s.device === "cpu" ? "⚪ CPU" : "🔵 " + escapeHtml(s.device || "?");
    const g = s.gpu ? ` — <b>${escapeHtml(s.gpu.name || "GPU")}</b> <code class="pci">${escapeHtml(s.gpu.pci_id || s.gpu.device_id || "PCI n/a")}</code>` : "";
    const note = s.note ? `<div class="cfg-note">${escapeHtml(s.note)}</div>` : "";
    const backend = key === "llm" ? (s.configured ? "remote API" : "built-in judge") : (s.provider || "");
    return `<tr><td>${label}</td><td>${escapeHtml(backend)}</td><td>${dev}${g}</td></tr>${note}`;
  };
  const gpuRows = (d.gpus || []).length
    ? d.gpus.map((g) => `<tr><td>${escapeHtml(g.name || (g.vendor ? g.vendor + " GPU" : "GPU"))}</td><td><code class="pci">${escapeHtml(g.pci_id || (g.device_id ? "dev " + g.device_id : "—"))}</code></td><td>${escapeHtml(g.vendor || "")}</td></tr>`).join("")
    : `<tr><td colspan="3">No GPU detected (everything runs on CPU).</td></tr>`;
  return `
    <div class="cfg-section">
      <h3>🖥️ Devices — where each part runs</h3>
      <div class="sub">Live status: which device (CPU or GPU) each component uses, and the GPU's name + PCI address. (Refresh: ${escapeHtml(d.platform || "")})</div>
      <table class="dev-table"><thead><tr><th>Component</th><th>Backend</th><th>Runs on</th></tr></thead>
        <tbody>
          ${svcRow("stt", "Speech-to-Text")}
          ${svcRow("tts", "Text-to-Speech")}
          ${svcRow("llm", "LLM (interpreter)")}
        </tbody>
      </table>
      <h4 class="dev-sub">GPUs detected</h4>
      <table class="dev-table"><thead><tr><th>Name</th><th>PCI address</th><th>Vendor</th></tr></thead>
        <tbody>${gpuRows}</tbody>
      </table>
    </div>
  `;
}

async function loadConfigForm() {
  const cfg = await api("/api/config");
  let devices = null;
  try { devices = await api("/api/devices"); } catch (_) {}
  let voices = [];
  try { voices = (await api("/api/voices")).voices || []; } catch (_) {}
  const t = cfg.tts, st = cfg.stt, l = cfg.llm;
  const whisperModels = [["medium.en", "medium.en — balanced (default)"], ["large-v3-turbo", "large-v3-turbo — most accurate, slower"], ["small.en", "small.en — fast, lighter"], ["base.en", "base.en — fastest, lower accuracy"]];

  const body = $("#configBody");
  body.innerHTML = devicesSection(devices) + `
    <div class="cfg-section">
      <h3>🔊 Text-to-Speech</h3>
      <div class="sub">How the app reads the word aloud. Kokoro (built-in) has the best natural English pronunciation.</div>
      <div class="cfg-grid">
        ${s("Provider", "tts_provider", t.provider, [["kokoro", "Kokoro (built-in)"], ["openai", "OpenAI-compatible server"], ["espeak", "espeak-ng (robotic)"]])}
        ${f("Voice", "tts_kokoro_voice", t.kokoro.voice, {full:true})}
        ${f("OpenAI base_url", "tts_openai_base_url", t.openai.base_url, {full:true, placeholder:"https://api.openai.com/v1"})}
        ${f("OpenAI api_key", "tts_openai_api_key", "", {full:true, type:"password", placeholder:t.openai.api_key})}
        ${s("OpenAI model", "tts_openai_model", t.openai.model, [["tts-1","tts-1"],["tts-1-hd","tts-1-hd"],["gpt-4o-mini","gpt-4o-mini"]])}
        ${f("OpenAI voice", "tts_openai_voice", t.openai.voice, {full:true})}
      </div>
      <div class="cfg-note">Kokoro voices: af_*, am_*, bf_*, bm_* (American/British, female/male). e.g. <b>af_heart</b>, <b>am_michael</b>, <b>bm_george</b>.</div>
    </div>

    <div class="cfg-section">
      <h3>🎙 Speech-to-Text</h3>
      <div class="sub">Turns your spoken answer into text. Whisper (built-in) runs locally; OpenAI-compatible works remotely.</div>
      <div class="cfg-grid">
        ${s("Provider", "stt_provider", st.provider, [["auto", "Auto — best available (whisper.cpp GPU if built, else faster-whisper)"], ["whisper", "Whisper — faster-whisper (CUDA/CPU)"], ["whisper_cpp", "Whisper.cpp (Vulkan/CUDA/CPU)"], ["openai", "OpenAI-compatible server"]])}
        ${s("Whisper model", "stt_whisper_model", st.whisper.model, whisperModels)}
        ${s("Device", "stt_whisper_device", st.whisper.device, [["auto","auto — CUDA if a GPU is present, else CPU"],["cuda","cuda (NVIDIA GPU)"],["cpu","cpu"]])}
        ${s("Compute type", "stt_whisper_compute_type", st.whisper.compute_type, [["auto","auto — f16 on CUDA, int8 on CPU"],["int8","int8"],["float16","float16"],["float32","float32"]])}
        ${f("OpenAI base_url", "stt_openai_base_url", st.openai.base_url, {full:true, placeholder:"https://api.openai.com/v1"})}
        ${f("OpenAI api_key", "stt_openai_api_key", "", {full:true, type:"password", placeholder:st.openai.api_key})}
        ${s("OpenAI model", "stt_openai_model", st.openai.model, [["whisper-1","whisper-1"],["whisper-1-2025-02-28","whisper-1-2025-02-28"]])}
      </div>
      <div class="cfg-note">First use of a new Whisper model downloads it once (a few seconds to a minute).</div>
    </div>

    <div class="cfg-section">
      <h3>🧠 LLM (interpret answers &amp; explain words)</h3>
      <div class="sub">Any OpenAI-compatible chat model. If left blank, the app uses the curated data + a simple built-in judge.</div>
      <div class="cfg-grid">
        ${f("Base URL", "llm_base_url", l.base_url, {full:true, placeholder:"https://api.openai.com/v1  (or http://localhost:11434/v1 for Ollama)"})}
        ${f("API key", "llm_api_key", "", {full:true, type:"password", placeholder:l.api_key})}
        ${f("Model", "llm_model", l.model, {full:true, placeholder:"gpt-4o-mini"})}
        ${f("Temperature", "llm_temperature", l.temperature, {type:"number", min:0})}
      </div>
      <div class="cfg-note">Ollama example → base <b>http://localhost:11434/v1</b>, model <b>llama3.1</b>, no key needed.</div>
    </div>
  `;
}

async function saveConfig() {
  const body = $("#configBody");
  const g = (name) => { const el = body.querySelector(`[name="${name}"]`); return el ? el.value : ""; };
  const gnum = (name) => { const v = parseFloat(g(name)); return isNaN(v) ? 0.3 : v; };

  const tts = {
    provider: g("tts_provider"),
    kokoro: { voice: g("tts_kokoro_voice") },
    openai: { base_url: g("tts_openai_base_url"), model: g("tts_openai_model"), voice: g("tts_openai_voice") },
  };
  if (g("tts_openai_api_key")) tts.openai.api_key = g("tts_openai_api_key");
  const stt = {
    provider: g("stt_provider"),
    whisper: { model: g("stt_whisper_model"), device: g("stt_whisper_device"), compute_type: g("stt_whisper_compute_type") },
    openai: { base_url: g("stt_openai_base_url"), model: g("stt_openai_model") },
  };
  if (g("stt_openai_api_key")) stt.openai.api_key = g("stt_openai_api_key");
  const llm = { base_url: g("llm_base_url"), model: g("llm_model"), temperature: gnum("llm_temperature") };
  if (g("llm_api_key")) llm.api_key = g("llm_api_key");

  const btn = $("#configSave");
  btn.disabled = true; btn.textContent = "Saving…";
  try {
    await api("/api/config", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tts, stt, llm }),
    });
    refreshVoices();
    updateStatusPill();
    closeConfig();
  } catch (e) {
    alert("Save failed: " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Save & apply";
  }
}

/* ------------------------------------------------------------------- boot */
async function refreshVoices() {
  let data = null;
  try { data = await api("/api/voices"); } catch (_) {}
  const voices = (data && data.voices) || [];
  const sel = $("#voiceSelect");
  sel.innerHTML = voices.map((v) => `<option value="${v}">${v}</option>`).join("") || `<option>am_michael</option>`;
  // 1) the user's saved pick (localStorage) wins;
  // 2) otherwise the server's configured default (e.g. am_michael);
  // 3) otherwise the first item.
  const saved = localStorage.getItem("spsb_voice");
  if (saved && voices.includes(saved)) sel.value = saved;
  else if (data && data.selected && voices.includes(data.selected)) sel.value = data.selected;
}

async function updateStatusPill() {
  const pill = $("#statusPill");
  let dev = null;
  try { dev = await api("/api/devices"); } catch (_) {}
  try {
    const h = await api("/api/health");
    const parts = [];
    if (h.llm) parts.push("LLM");
    if (h.tts.configured) parts.push("TTS");
    if (h.stt.configured) parts.push("STT");
    pill.textContent = parts.length ? "ready: " + parts.join(" · ") : "running (set LLM for full features)";
    pill.className = "pill " + (h.llm ? "ok" : "warn");
    // Device summary in the foot note — three short lines, one per back-end.
    const devTag = (s) => {
      if (!s) return "";
      if (s.device === "gpu") {
        const pci = s.gpu && (s.gpu.pci_id || s.gpu.device_id);
        return ` [GPU${pci ? ` ${pci}` : ""}]`;
      }
      if (s.device === "cpu") return " [CPU]";
      if (s.device) return ` [${s.device}]`;
      return "";
    };
    const d = dev ? dev.services : {};
    const llmLine = h.llm ? "configured (remote)" : "not set — built-in judge";
    $("#footNote").innerHTML =
      `TTS: ${h.tts.model}${devTag(d.tts)}<br>` +
      `STT: ${h.stt.model}${devTag(d.stt)}<br>` +
      `LLM: ${llmLine}`;
  } catch (_) {
    pill.textContent = "offline"; pill.className = "pill warn";
  }
}

function shuffleInPlace(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

// Move to the first not-yet-used word after queue position ``from`` (wrapping).
// ``used`` holds word indices (so it stays valid across re-shuffles). Returns
// the queue position, or -1 if every word has been used.
function nextUnused(from) {
  const n = state.order.length;
  for (let k = 1; k <= n; k++) {
    const i = (from + k) % n;
    if (!state.used.has(state.order[i])) return i;
  }
  return -1; // every word was used
}

function nextWord() {
  if (!state.words.length) return;
  state.used.add(state.order[state.pos]); // don't ask the current word again this round
  const i = nextUnused(state.pos);
  if (i === -1) {
    state.used.clear();        // all words were used — new round, new random order
    shuffleInPlace(state.order);
    state.pos = 0;
  } else {
    state.pos = i;
  }
  showWord(true);
}
function prevWord() { state.pos = (state.pos - 1 + state.words.length) % Math.max(1, state.words.length); showWord(true); }
function shuffleWords() {
  // Re-pick a random order; already-used words are still skipped (no repeats
  // until every word in the set has been seen).
  shuffleInPlace(state.order);
  const i = nextUnused(0);
  state.pos = i === -1 ? 0 : i; showWord(true);
}

function escapeHtml(s) { return (s == null ? "" : String(s)).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function escapeAttr(s) { return escapeHtml(s); }

async function init() {
  const data = await api("/api/categories");
  state.categories = data.categories.map((c) => ({ name: c, count: data.counts[c] }));
  state.selected = new Set(data.categories); // default: all
  renderDifficulty();
  await refreshVoices();   // before the first word plays: the dropdown must hold the saved voice
  await reloadWords();     // (auto-play reads voiceSelect; a not-yet-loaded dropdown meant af_heart on word #1)
  updateStatusPill();

  $("#nextBtn").onclick = nextWord;
  $("#prevBtn").onclick = prevWord;
  $("#shuffleBtn").onclick = shuffleWords;
  $("#listenBtn").onclick = listenWord;
  $("#espeakBtn").onclick = listenEspeak;
  $("#recordBtn").onclick = toggleRecord;
  $("#typeBtn").onclick = submitTyped;
  $("#typeInput").addEventListener("keydown", (e) => { if (e.key === "Enter") submitTyped(); });
  // All chips answer by TTS only — nothing is shown on screen, so the
  // spelling is never revealed (the user relies on their ears).
  $$(".ask-chip").forEach((c) => (c.onclick = () => speakAnswer(c.dataset.q)));
  $("#configBtn").onclick = openConfig;
  $("#configCancel").onclick = closeConfig;
  $("#configSave").onclick = saveConfig;
  $$("#configModal [data-close]").forEach((el) => (el.onclick = closeConfig));
  $("#clearLogBtn").onclick = () => { state.history = []; renderHistory(); };
  $("#voiceSelect").onchange = () => localStorage.setItem("spsb_voice", $("#voiceSelect").value);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { stopAudio(); return; }  // works even while typing
    if (e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight") nextWord();
    if (e.key === "ArrowLeft") prevWord();
    if (e.key === "l") listenWord();
    if (e.key === "e") listenEspeak();
  });
}

init().catch((e) => { alert("Startup error: " + e.message); });

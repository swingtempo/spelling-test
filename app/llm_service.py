"""Large-language-model integration.

Used for two things:

1. **Interpret** -- decide whether the learner spelled / said the word
   correctly, based on the raw speech-to-text transcript.
2. **Ask** -- answer student questions about a word (definition, part of
   speech, language of origin, example sentence, or a free-form question).

   The whole curated CSV row is handed to the model, with a HARD RULE: if the
   question asks for the definition, part of speech, language of origin, or
   example sentence, the model must reply with that value VERBATIM -- it never
   answers those from its own knowledge, and it never reuses those values for
   anything else.

The model is any OpenAI-compatible ``POST /chat/completions`` server
(OpenAI, Groq, Mistral, Ollama, vLLM, ...). Thinking / chain-of-thought is
explicitly disabled (``reasoning_effort: "none`` / ``thinking: disabled`` plus
prompt instructions), so answers come back directly. If no model is configured,
the app degrades gracefully: it serves the curated CSV definition directly and
uses a light-weight heuristic for the spelling judgment, so the app still works
end-to-end without an external LLM.
"""

from __future__ import annotations

import difflib
import json
import re
from typing import Any, Dict, List, Optional

import requests

from .config import config
from .wordbank import Word


class LLMError(RuntimeError):
    pass


class LLMService:
    def __init__(self) -> None:
        self.enabled: Optional[bool] = None

    # ------------------------------------------------------------------ chat
    def _chat(self, messages: List[Dict], temperature: Optional[float] = None,
              max_tokens: Optional[int] = None) -> Optional[str]:
        cfg = config.get()
        if not cfg.llm_configured:
            return None
        base = cfg.llm.base_url.rstrip("/")
        body: Dict[str, Any] = {
            "model": cfg.llm.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else cfg.llm.temperature,
            "max_tokens": max_tokens or cfg.max_tokens() if hasattr(cfg, "max_tokens") else cfg.llm.max_tokens,
            # No thinking / no chain-of-thought: disable reasoning output so the
            # model replies directly (OpenAI: reasoning_effort, vLLM/Grok-style:
            # thinking). Unknown parameters are ignored by servers that lack them.
            "reasoning_effort": "none",
            "thinking": {"type": "disabled"},
        }
        headers = {}
        if cfg.llm.api_key:
            headers["Authorization"] = f"Bearer {cfg.llm.api_key}"
        url = f"{base}/chat/completions"
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=90)
        except requests.RequestException as exc:
            raise LLMError(f"Could not reach LLM at {url}: {exc}")
        if resp.status_code == 404 and "/v1" not in base:
            resp = requests.post(f"{base}/v1/chat/completions", json=body,
                                 headers=headers, timeout=90)
        if resp.status_code != 200:
            raise LLMError(f"LLM error {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMError(f"Unexpected LLM response: {resp.text[:300]}")

    def is_configured(self) -> bool:
        return config.get().llm_configured

    # ---------------------------------------------------------- interpretation
    def interpret(self, word: Word, transcript: str) -> Dict[str, Any]:
        """Judge whether the learner's spoken answer is a correct spelling/saying
        of ``word``. Uses the LLM when configured, else a heuristic fallback."""
        transcript = (transcript or "").strip()
        llm = self._chat(self._interpret_messages(word, transcript),
                         temperature=0.2, max_tokens=400)
        if llm is None:
            return self._heuristic_interpret(word, transcript)
        parsed = _parse_json(llm)
        if not isinstance(parsed, dict) or "correct" not in parsed:
            # The model did not return clean JSON -- surface the raw text.
            return {
                "correct": None,
                "confidence": 0.0,
                "heard_as": _guess_word(transcript, word.word),
                "feedback": llm.strip(),
                "backend": "llm",
            }
        parsed.setdefault("backend", "llm")
        return parsed

    def _interpret_messages(self, word: Word, transcript: str) -> List[Dict]:
        system = (
            "You are a patient spelling-bee coach. The learner was asked to SPELL a "
            "target word using the standard protocol: say the word, then spell it "
            "letter by letter, then say the word again. Their full spoken answer was "
            "transcribed by automatic speech recognition, so the transcript may be "
            "imperfect or normalised (individual letters are often collapsed back into "
            "a word).\n"
            "PRIMARY JOB: judge the spelling they attempted.\n"
            "Questions: the learner may, while spelling, ask a question about the "
            "word -- about its definition, part of speech, language of origin, or "
            "example sentence. If and only if the transcript contains such a clear "
            "question, answer it in the \"answered_question\" field using the curated "
            "value for that item VERBATIM. If no such question was asked, set "
            "\"answered_question\" to null.\n"
            "NEVER volunteer a definition, part of speech, language of origin, or "
            "example sentence on your own initiative -- you may share those only in "
            "direct response to a question the learner actually asked, and never "
            "combine more than one of them.\n"
            "Reply with a single JSON object."
        )
        user = f"""Target word: "{word.word}"
Part of speech: {word.part_of_speech or "n/a"}
Pronunciation (IPA-ish): {word.pronunciation or "n/a"}
Known homophone: {word.homophone or "none"}
Definition (curated -- only for answering if asked, never to volunteer): {word.definition or "n/a"}
Language of origin (curated -- only for answering if asked, never to volunteer): {word.language_of_origin or "n/a"}
Example sentence (curated -- only for answering if asked, never to volunteer): {word.example_sentence or "n/a"}
Learner's full transcribed answer (word, spelling, word): "{transcript or "n/a"}"

Judge whether the spelling they gave is correct for the target word.
If they also asked a clear question about the definition, part of speech, language
of origin, or example sentence, put that curated value VERBATIM in
"answered_question" (otherwise null).
Return ONLY this JSON object (no prose, no code fences):
{{
  "correct": <true|false|null if uncertain>,
  "confidence": <number 0.0-1.0>,
  "heard_as": "<the whole utterance, best effort>",
  "spelled_as": "<the letter sequence they spelled, best effort, e.g. v-i-g-i-l-a-n-t>",
  "issues": "<which letters, if any, were missed/swapped/misheard, or 'none'>",
  "answered_question": "<the curated value for the one thing they asked about, VERBATIM, or null if they asked nothing>",
  "feedback": "<1-3 warm, specific sentences; always include the correct spelling>"
}}"""
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _heuristic_interpret(self, word: Word, transcript: str) -> Dict[str, Any]:
        if not transcript:
            return {
                "correct": False,
                "confidence": 0.0,
                "heard_as": "",
                "issues": "No speech detected.",
                "feedback": "I could not hear an answer. Tap record and try again.",
                "backend": "heuristic",
            }
        norm_t = _normalize(transcript)
        norm_w = _normalize(word.word)

        # Protocol is word -> spelling -> word. Try to pull the letter run out.
        letters = _extract_letters(transcript)
        if letters:
            spelled = "-".join(letters)
            if letters == norm_w:
                return {
                    "correct": True,
                    "confidence": 0.85,
                    "heard_as": norm_w,
                    "spelled_as": spelled,
                    "issues": "none",
                    "feedback": (
                        f"Correct — you spelled it right: {spelled}. "
                        f"That is exactly \"{word.word}\"."
                    ),
                    "backend": "heuristic",
                }
            return {
                "correct": False,
                "confidence": 0.6,
                "heard_as": norm_w if norm_w in norm_t else _guess_word(transcript, word.word),
                "spelled_as": spelled,
                "issues": f"Letters you gave: {spelled}.",
                "feedback": (
                    f"Close — you spelled {spelled}, but it is \"{word.word}\" "
                    f"(pronounced {word.pronunciation or 'n/a'}). Try it once more."
                ),
                "backend": "heuristic",
            }

        # No clear letter run. If they at least said the word, lean correct
        # but nudge them to spell it out.
        if norm_w and norm_w in norm_t:
            return {
                "correct": True,
                "confidence": 0.5,
                "heard_as": norm_w,
                "spelled_as": norm_w,
                "issues": "You said the word, but the letters weren't clearly separable.",
                "feedback": (
                    f"I heard you say \"{word.word}\" — nice! To be sure, spell it "
                    f"out slowly, one letter at a time."
                ),
                "backend": "heuristic",
            }

        ratio = difflib.SequenceMatcher(None, norm_t, norm_w).ratio()
        closest = _guess_word(transcript, word.word)
        return {
            "correct": False,
            "confidence": round(ratio, 2),
            "heard_as": closest,
            "spelled_as": closest,
            "issues": f"Sounded most like \"{closest}\"; re-check the spelling of \"{word.word}\".",
            "feedback": (
                f"Not quite — I heard \"{closest}\". The word is "
                f"\"{word.word}\" (pronounced {word.pronunciation or 'n/a'}). "
                f"Say it again slowly."
            ),
            "backend": "heuristic",
        }

    # -------------------------------------------------------------------- ask
    def ask(self, word: Word, question: str) -> Dict[str, Any]:
        """Answer a structured question about a word.

        ``question`` is one of: ``definition``, ``part_of_speech``,
        ``language_of_origin``, ``example_sentence``. The curated row is handed
        to the LLM, which must reply VERBATIM with the matching column value.
        """
        return self._ask_llm(word, question)

    def ask_free(self, word: Word, question_text: str) -> Dict[str, Any]:
        """Answer a free-form question about a word.

        The curated row is handed to the LLM. If the question asks for the
        definition, part of speech, language of origin, or example sentence,
        the LLM must reply with that value **verbatim** -- it is not allowed to
        answer those from its own knowledge, and it must not reuse those values
        for anything else.
        """
        return self._ask_llm(word, question_text)

    def _ask_llm(self, word: Word, question_text: str) -> Dict[str, Any]:
        llm = self._chat(
            self._ask_messages(word, question_text), temperature=0.4, max_tokens=500
        )
        if llm is None:
            # Structured question keys: serve exactly that column. Anything else
            # (free text, or a mangled spelling) is NOT answered on a whim.
            values = {
                "definition": word.definition,
                "part_of_speech": word.part_of_speech,
                "language_of_origin": word.language_of_origin,
                "example_sentence": word.example_sentence,
            }
            if question_text in values and values[question_text]:
                return {"answer": values[question_text], "source": "csv",
                       "question": question_text}
            return {
                "answer": (
                    f"I didn't quite catch a question. You can ask me for the "
                    f"definition, part of speech, origin, or an example sentence "
                    f"for {word.word}."
                ),
                "source": "csv",
                "question": question_text,
            }
        return {"answer": llm.strip(), "source": "llm", "question": question_text}

    def _ask_messages(self, word: Word, question_text: str) -> List[Dict]:
        system = (
            "You are a helpful language coach. A single row of curated data about a "
            "word is given below. Answer the student's question -- but only what they "
            "actually asked.\n"
            "HARD RULES:\n"
            "1. Answer at most ONE aspect of the word per reply (definition, part of "
            "speech, language of origin, or example sentence) -- the one they asked "
            "for. Never combine aspects, and never volunteer unrequested ones.\n"
            "2. If the question asks for the definition, the part of speech, the "
            "language of origin, or the example sentence, reply with that exact "
            "value VERBATIM and nothing else. Do not rephrase, reword, frame, or "
            "add to it.\n"
            "3. The provided definition, language of origin, and example sentence are "
            "ONLY for answering a question about that specific item. Never quote, "
            "paraphrase, or reuse them for anything else.\n"
            "4. Never give a definition, an etymology, a language of origin, or an "
            "example sentence from your own knowledge -- if the data does not "
            "contain it, say you don't have it yet.\n"
            "5. If the student's message is NOT a coherent question about the word "
            "(e.g. it is just the word itself, a run of letters, or garbled speech), "
            "do NOT volunteer any information. Reply with one short sentence saying "
            "you didn't catch a question, and that they can ask for the definition, "
            "part of speech, origin, or an example sentence.\n"
            "6. Keep any answer to 1-2 sentences, with no preamble, no summary, and "
            "no extra explanation.\n"
            "7. NO THINKING: do not output any thinking, chain-of-thought, or "
            "reasoning. Answer immediately and only."
        )
        user = (
            f"Curated data for word: \"{word.word}\"\n"
            f"- Part of speech: {word.part_of_speech or 'n/a'}\n"
            f"- Definition: {word.definition or 'n/a'}\n"
            f"- Language of origin: {word.language_of_origin or 'n/a'}\n"
            f"- Example sentence: {word.example_sentence or 'n/a'}\n"
            f"- Pronunciation: {word.pronunciation or 'n/a'}\n\n"
            f"Student's question: {question_text}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

# ---------------------------------------------------------------- helpers
def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _extract_letters(transcript: str) -> Optional[str]:
    """Find a run of single letters (the spelled word) in the transcript.

    Handles the word->spelling->word protocol, e.g. "consensus c o n s e n s u s
    consensus" -> "consensus". Returns None if no clear letter run is present.
    """
    tokens = (transcript or "").lower().split()
    best: List[str] = []
    cur: List[str] = []
    for tok in tokens:
        if re.fullmatch(r"[a-z]", tok):
            cur.append(tok)
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    if len(cur) > len(best):
        best = cur
    if len(best) >= 3:  # a plausible spelled-word run
        return "".join(best)
    return None


def _guess_word(transcript: str, target: str) -> str:
    norm_t = _normalize(transcript)
    norm_w = _normalize(target)
    if norm_t == norm_w:
        return target
    # Prefer a real dictionary-ish guess: the closest word from the transcript.
    words = [w for w in re.findall(r"[a-z']+", (transcript or "").lower()) if w]
    if words:
        best = max(words, key=lambda w: difflib.SequenceMatcher(None, w, norm_w).ratio())
        return best
    return norm_t or ""


def _parse_json(text: str) -> Optional[Any]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Direct parse.
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find the first {...} block.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


# Module-level singleton.
llm = LLMService()

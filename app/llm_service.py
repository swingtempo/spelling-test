"""Large-language-model integration.

Used for two things:

1. **Interpret** -- decide whether the learner spelled / said the word
   correctly, based on the raw speech-to-text transcript.
2. **Ask** -- answer student questions about a word (definition, part of
   speech, language of origin, example sentence, or a free-form question).

   The four core facts (definition, part of speech, language of origin,
   example sentence) are ALWAYS served verbatim from the curated CSV --
   the model never answers them from its own knowledge, not even for
   free-form questions that ask for those facts.

The model is any OpenAI-compatible ``POST /chat/completions`` server
(OpenAI, Groq, Mistral, Ollama, vLLM, ...). If no model is configured, the
app degrades gracefully: it serves the curated CSV fields directly and uses a
light-weight heuristic for the spelling judgment, so the app still works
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
            "a word). Focus on judging the spelling they attempted, and reply with a "
            "single JSON object."
        )
        user = f"""Target word: "{word.word}"
Part of speech: {word.part_of_speech or "n/a"}
Pronunciation (IPA-ish): {word.pronunciation or "n/a"}
Known homophone: {word.homophone or "none"}
Learner's full transcribed answer (word, spelling, word): "{transcript or "n/a"}"

Judge whether the spelling they gave is correct for the target word.
Return ONLY this JSON object (no prose, no code fences):
{{
  "correct": <true|false|null if uncertain>,
  "confidence": <number 0.0-1.0>,
  "heard_as": "<the whole utterance, best effort>",
  "spelled_as": "<the letter sequence they spelled, best effort, e.g. v-i-g-i-l-a-n-t>",
  "issues": "<which letters, if any, were missed/swapped/misheard, or 'none'>",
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
        ``language_of_origin``, ``example_sentence``.

        Every one of these is served **verbatim from the curated CSV** —
        the model is never allowed to paraphrase, expand, or invent (e.g.
        its own example sentences or etymologies).
        """
        direct = _direct_answer(word, question)
        if direct:
            return {"answer": direct, "source": "csv", "question": question}
        return {
            "answer": f"I don't have that for \"{word.word}\" yet.",
            "source": "csv",
            "question": question,
        }

    def ask_free(self, word: Word, question_text: str) -> Dict[str, Any]:
        """Answer a free-form question about a word.

        If the question asks for one of the core facts (definition, part of
        speech, language of origin, example sentence), the answer is served
        **verbatim from the curated CSV** -- the model is not allowed to
        answer those from its own knowledge. Only genuinely other questions
        go to the LLM.
        """
        kind = _classify_fact_question(question_text)
        if kind:
            direct = _direct_answer(word, kind)
            if direct:
                return {"answer": direct, "source": "csv", "question": kind, "matched": question_text}
        llm = self._chat(
            self._free_messages(word, question_text), temperature=0.4, max_tokens=500
        )
        if llm is None:
            return {
                "answer": (
                    "I don't have an LLM configured, so I can only share the "
                    "curated data: " + _direct_answer(word, "definition")
                ),
                "source": "csv",
                "question": question_text,
            }
        return {"answer": llm.strip(), "source": "llm", "question": question_text}

    def _free_messages(self, word: Word, question_text: str) -> List[Dict]:
        system = (
            "You are a helpful language coach. Answer the student's question about "
            "the word, grounded in the data provided and expanded with your own "
            "knowledge where the data is silent. Keep it to 2-5 sentences.\n"
            "HARD RULE: for the definition, part of speech, language of origin, "
            "or example sentence, you may only quote the values given below "
            "VERBATIM. Never define the word, give an etymology, or give an "
            "example sentence from your own knowledge -- only the provided data."
        )
        user = (
            f"Word: \"{word.word}\"\n"
            f"- Part of speech: {word.part_of_speech or 'n/a'}\n"
            f"- Definition: {word.definition or 'n/a'}\n"
            f"- Language of origin: {word.language_of_origin or 'n/a'}\n"
            f"- Example sentence: {word.example_sentence or 'n/a'}\n"
            f"- Pronunciation: {word.pronunciation or 'n/a'}\n\n"
            f"Student's question: {question_text}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Free-form questions that are really asking for one of the core facts.
# Checked most-specific first; a match means the CSV column is served verbatim
# instead of the model answering from its own knowledge.
_FACT_PATTERNS = [
    ("example_sentence", re.compile(
        r"\bexample\b|example sentence|in a sentence|sentence using|use it in "
        r"a sentence|show me a sentence", re.I)),
    ("language_of_origin", re.compile(
        r"\borigin(s|al)?\b|etymolog|where does (it|this|the word) come from|"
        r"what (language|word) (is|does|came)|from what language|language of "
        r"origin|comes from|derived from|borrowed from", re.I)),
    ("part_of_speech", re.compile(
        r"\bpart of speech\b|\b(noun|verb|adjective|adverb)\b|what kind of word|"
        r"grammatical", re.I)),
    ("definition", re.compile(
        r"\bdefinition\b|what does \w+ mean|what's (the|a) definition|\bmean(s|ing)?\b|"
        r"\bmeaning\b|\bdefine\b", re.I)),
]


def _classify_fact_question(question_text: str) -> Optional[str]:
    for kind, rx in _FACT_PATTERNS:
        if rx.search(question_text or ""):
            return kind
    return None


def _direct_answer(word: Word, question: str) -> str:
    if question == "definition":
        # A period (not a colon) — TTS reads a colon awkwardly; a period gives
        # a natural pause between the word and its definition.
        return f"Definition of {word.word}... {word.definition}"
    # Verbatim curated values in a short frame sentence (the values themselves
    # are never altered or invented).
    if question == "part_of_speech":
        article = "an" if word.part_of_speech and word.part_of_speech[0].lower() in "aeiou" else "a"
        return f"This is {article} {word.part_of_speech}."
    if question == "language_of_origin":
        return f"The language of origin is: {word.language_of_origin}."
    if question == "example_sentence":
        return word.example_sentence
    return ""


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

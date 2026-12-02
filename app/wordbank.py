"""Load and query the spelling word list from ``spelling_list.csv``."""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Word:
    word: str
    category: str
    part_of_speech: str
    language_of_origin: str
    definition: str
    example_sentence: str
    pronunciation: str
    homophone: str
    source_page: str

    def to_dict(self) -> Dict:
        return asdict(self)


class WordBank:
    def __init__(self, path: Path):
        self.path = path
        self.words: List[Word] = []
        self._by_word: Dict[str, Word] = {}
        self._load()

    def _load(self) -> None:
        with open(self.path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                word = Word(
                    word=(row.get("word") or "").strip(),
                    category=(row.get("category") or "").strip(),
                    part_of_speech=(row.get("part_of_speech") or "").strip(),
                    language_of_origin=(row.get("language_of_origin") or "").strip(),
                    definition=(row.get("definition") or "").strip(),
                    example_sentence=(row.get("example_sentence") or "").strip(),
                    pronunciation=(row.get("pronunciation") or "").strip(),
                    homophone=(row.get("homophone") or "").strip(),
                    source_page=(row.get("source_page") or "").strip(),
                )
                if word.word:
                    self.words.append(word)
                    self._by_word[word.word.lower()] = word

    @property
    def categories(self) -> List[str]:
        seen: List[str] = []
        for w in self.words:
            if w.category and w.category not in seen:
                seen.append(w.category)
        return seen

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for w in self.words:
            out[w.category] = out.get(w.category, 0) + 1
        return out

    def get(self, word: str) -> Optional[Word]:
        return self._by_word.get(word.lower())

    def filter(self, categories: Optional[List[str]] = None) -> List[Word]:
        if not categories:
            return list(self.words)
        wanted = {c.strip() for c in categories}
        return [w for w in self.words if w.category in wanted]


# Module-level singleton (lazy).
_wordbank: Optional[WordBank] = None


def get_wordbank() -> WordBank:
    global _wordbank
    if _wordbank is None:
        _wordbank = WordBank(Path(__file__).resolve().parent.parent / "spelling_list.csv")
    return _wordbank

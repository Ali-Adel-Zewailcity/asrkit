"""Pronunciation lexicon: word -> phone sequence (used to build sentence HMMs for alignment)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping


class Lexicon:
    """Maps words to phone sequences. Words may have several pronunciations."""

    def __init__(self, entries: Mapping[str, list[str]] | None = None):
        self._entries: dict[str, list[list[str]]] = {}
        for word, phones in (entries or {}).items():
            self.add(word, phones)

    def add(self, word: str, phones: Iterable[str]) -> None:
        self._entries.setdefault(word, []).append(list(phones))

    def __contains__(self, word: str) -> bool:
        return word in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def words(self) -> list[str]:
        return sorted(self._entries)

    def pronunciations(self, word: str) -> list[list[str]]:
        return [list(p) for p in self._entries[word]]

    def phones(self, word: str, variant: int = 0) -> list[str]:
        """Phones of one pronunciation of ``word`` (default: the first)."""
        return list(self._entries[word][variant])

    def phone_set(self) -> list[str]:
        return sorted({p for prons in self._entries.values() for pron in prons for p in pron})

    def sentence_phones(self, words: Iterable[str]) -> list[str]:
        """Concatenate the first pronunciation of every word."""
        out: list[str] = []
        for w in words:
            out.extend(self.phones(w))
        return out

    @classmethod
    def from_file(cls, path, comment_prefixes: tuple[str, ...] = (";;;", "#"), encoding: str = "utf-8") -> "Lexicon":
        """Read a pronunciation dictionary: one ``word phone phone ...`` entry per line
        (CMUdict / Kaldi ``lexicon.txt`` style). ``WORD(2)`` style variant suffixes are accepted."""
        lex = cls()
        for line in Path(path).read_text(encoding=encoding).splitlines():
            line = line.strip()
            if not line or line.startswith(comment_prefixes):
                continue
            word, *phones = line.split()
            if word.endswith(")") and "(" in word:
                word = word[: word.rindex("(")]
            lex.add(word, phones)
        return lex

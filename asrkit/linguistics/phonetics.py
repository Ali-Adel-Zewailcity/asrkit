"""Phones and syllables: vowel/consonant and voicing lookup, syllable = onset + nucleus + coda."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Phone:
    symbol: str
    is_vowel: bool
    voiced: bool
    manner: str            # vowel | plosive | fricative | nasal | liquid | glide


def _v(s): return Phone(s, True, True, "vowel")


PHONES: dict[str, Phone] = {p.symbol: p for p in [
    _v("a"), _v("aː"), _v("æ"), _v("i"), _v("iː"), _v("u"), _v("uː"), _v("ə"), _v("e"), _v("o"),
    Phone("b", False, True, "plosive"), Phone("p", False, False, "plosive"),
    Phone("d", False, True, "plosive"), Phone("t", False, False, "plosive"),
    Phone("g", False, True, "plosive"), Phone("k", False, False, "plosive"),
    Phone("s", False, False, "fricative"), Phone("f", False, False, "fricative"),
    Phone("z", False, True, "fricative"), Phone("v", False, True, "fricative"),
    Phone("m", False, True, "nasal"), Phone("n", False, True, "nasal"),
    Phone("l", False, True, "liquid"), Phone("r", False, True, "liquid"),
    Phone("w", False, True, "glide"), Phone("j", False, True, "glide"),
]}


def is_vowel(symbol: str) -> bool:
    return PHONES[symbol].is_vowel


def is_voiced(symbol: str) -> bool:
    """Voiced sounds have an F0 (vocal folds vibrate); voiceless ones (/s/, /p/) do not."""
    return PHONES[symbol].voiced


@dataclass(frozen=True)
class Syllable:
    onset: tuple[str, ...]
    nucleus: str
    coda: tuple[str, ...]

    @property
    def rime(self) -> tuple[str, ...]:
        """Nucleus + coda."""
        return (self.nucleus, *self.coda)

    @property
    def phones(self) -> tuple[str, ...]:
        return (*self.onset, self.nucleus, *self.coda)


def parse_syllable(phones, syllabic: set[str] | None = None) -> Syllable:
    """Split one syllable's phones around its single nucleus (the first vowel).

    ``syllabic`` lists consonants that may serve as nucleus (e.g. the /n/ of "button").
    """
    syllabic = syllabic or set()
    nuclei = [i for i, p in enumerate(phones) if is_vowel(p) or p in syllabic]
    if not nuclei:
        raise ValueError("a syllable needs a nucleus")
    k = nuclei[0]
    return Syllable(tuple(phones[:k]), phones[k], tuple(phones[k + 1:]))


def count_syllables(phones) -> int:
    """One syllable per vowel nucleus."""
    return sum(is_vowel(p) for p in phones)

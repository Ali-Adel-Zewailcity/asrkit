"""Quality filters for weakly supervised (audio, transcript) pairs scraped from the web.

A large share of web transcripts was itself produced by an older speech recogniser.  Training on it
teaches the model that system's habits instead of the language.  Machine output tends to have spelling
and punctuation habits that people do not: no commas, no question marks, one letter case.  The other
helpers remove duplicated transcripts and transcripts that overlap with evaluation text.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

__all__ = ["machine_transcript_signals", "looks_machine_generated", "normalize_for_match", "shingles",
           "jaccard", "find_near_duplicates", "deduplicate", "find_contaminated"]

_COMMAS = ",،、，"
_QUESTIONS = "?؟？"
_SENTENCE_END = ".!?؟。！？…"


def machine_transcript_signals(text: str) -> dict:
    """Surface signals of machine-written text (each ``True`` is evidence, none is proof).

    Keys: ``n_words``, ``no_comma``, ``no_question_mark``, ``no_sentence_punctuation``,
    ``single_case`` (all cased letters upper or all lower; scripts without case never trigger it),
    ``no_punctuation`` (not one punctuation mark).
    """
    letters = [c for c in text if c.isalpha()]
    cased = [c for c in letters if c.lower() != c.upper()]
    single_case = len(cased) >= 8 and (all(c.islower() for c in cased) or all(c.isupper() for c in cased))
    punct = [c for c in text if unicodedata.category(c).startswith("P")]
    return {
        "n_words": len(text.split()),
        "no_comma": not any(c in _COMMAS for c in text),
        "no_question_mark": not any(c in _QUESTIONS for c in text),
        "no_sentence_punctuation": not any(c in _SENTENCE_END for c in text),
        "single_case": single_case,
        "no_punctuation": len(punct) == 0,
    }


def looks_machine_generated(text: str, min_words: int = 20) -> bool:
    """Heuristic: single-case text, or long text with no punctuation at all, or long text that has neither
    a comma nor a question mark nor a sentence end.  Short texts are only judged on letter case.

    ``min_words`` is the length from which missing punctuation counts as evidence.
    """
    s = machine_transcript_signals(text)
    if s["single_case"]:
        return True
    if s["n_words"] < min_words:
        return False
    return s["no_punctuation"] or (s["no_comma"] and s["no_question_mark"] and s["no_sentence_punctuation"])


def normalize_for_match(text: str) -> str:
    """Casefold, drop punctuation, collapse whitespace: the form used to compare transcripts."""
    t = unicodedata.normalize("NFKC", text).casefold()
    t = "".join(c if not unicodedata.category(c).startswith(("P", "S")) else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


def shingles(text: str, n: int = 3) -> set:
    """Set of word ``n``-grams of the normalised text (the whole text if it has fewer than ``n`` words)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    w = normalize_for_match(text).split()
    if len(w) <= n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    """``|a & b| / |a | b|`` (0 for two empty sets)."""
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def find_near_duplicates(texts: Sequence[str], threshold: float = 0.8, n: int = 3) -> list[tuple]:
    """Index pairs ``(i, j)``, ``i < j``, whose shingle Jaccard similarity is ``>= threshold``.

    An inverted index over shingles means only texts that share at least one shingle are compared.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    sh = [shingles(t, n) for t in texts]
    index: dict = {}
    pairs = set()
    for j, s in enumerate(sh):
        cand = {i for g in s for i in index.get(g, ())}
        for i in cand:
            if jaccard(sh[i], s) >= threshold:
                pairs.add((i, j))
        for g in s:
            index.setdefault(g, []).append(j)
    return sorted(pairs)


def deduplicate(texts: Sequence[str], threshold: float = 0.8, n: int = 3) -> list[int]:
    """Indices to keep: the first of every group of (near-)identical transcripts."""
    drop = {j for _, j in find_near_duplicates(texts, threshold, n)}
    return [i for i in range(len(texts)) if i not in drop]


def find_contaminated(train_texts: Sequence[str], eval_texts: Iterable[str], threshold: float = 0.8,
                      n: int = 3) -> list[int]:
    """Indices of training transcripts that (nearly) repeat an evaluation transcript.

    Removing them keeps a benchmark a test set, so scores on it stay zero-shot.
    """
    eval_texts = list(eval_texts)
    index: dict = {}
    eval_sh = [shingles(t, n) for t in eval_texts]
    for j, s in enumerate(eval_sh):
        for g in s:
            index.setdefault(g, []).append(j)
    bad = []
    for i, t in enumerate(train_texts):
        s = shingles(t, n)
        cand = {j for g in s for j in index.get(g, ())}
        if any(jaccard(s, eval_sh[j]) >= threshold for j in cand):
            bad.append(i)
    return bad

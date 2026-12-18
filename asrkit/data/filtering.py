"""Filtering weakly supervised (audio, transcript) pairs.

The filters decide what a large scraped corpus is worth: drop transcripts that look machine-written,
transcripts whose audio is not in the claimed language, near-duplicates, and anything that overlaps
with evaluation text.  The detectors are passed in as functions, so any language-identification model
can be used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from ..text.quality import deduplicate, find_contaminated, looks_machine_generated
from .manifest import Utterance

__all__ = ["FilterReport", "filter_weak_pairs"]


@dataclass
class FilterReport:
    """Result of :func:`filter_weak_pairs`: kept pairs and, per reason, the pairs that were dropped."""

    kept: list
    rejected: dict = field(default_factory=dict)

    @property
    def n_rejected(self) -> int:
        return sum(len(v) for v in self.rejected.values())

    @property
    def keep_fraction(self) -> float:
        n = len(self.kept) + self.n_rejected
        return len(self.kept) / n if n else 0.0


def filter_weak_pairs(utterances: Iterable[Utterance], *, machine_filter: bool = True, min_words: int = 20,
                      spoken_language_fn: Callable[[Utterance], str] | None = None,
                      expected_language: str | None = None, dedupe_threshold: float | None = 0.8,
                      eval_texts: Sequence[str] | None = None, contamination_threshold: float = 0.8,
                      min_chars: int = 1) -> FilterReport:
    """Apply the filters in order and report why each rejected pair was dropped.

    Order and reasons: ``"empty"`` (fewer than ``min_chars`` characters), ``"machine_generated"``,
    ``"language_mismatch"`` (``spoken_language_fn(utt)`` differs from the language the transcript claims:
    ``expected_language`` or ``utt.extra["language"]``), ``"contaminated"`` (overlaps ``eval_texts``),
    ``"duplicate"`` (near-identical to an earlier kept transcript; skipped when ``dedupe_threshold`` is ``None``).
    """
    utts = list(utterances)
    rejected: dict = {}

    def drop(reason: str, items: Iterable[Utterance]) -> None:
        items = list(items)
        if items:
            rejected.setdefault(reason, []).extend(items)

    cur = []
    for u in utts:
        if len(u.text.strip()) < min_chars:
            drop("empty", [u])
        else:
            cur.append(u)
    if machine_filter:
        nxt = []
        for u in cur:
            (drop("machine_generated", [u]) if looks_machine_generated(u.text, min_words) else nxt.append(u))
        cur = nxt
    if spoken_language_fn is not None:
        nxt = []
        for u in cur:
            claimed = expected_language or u.extra.get("language")
            if claimed is not None and spoken_language_fn(u) != claimed:
                drop("language_mismatch", [u])
            else:
                nxt.append(u)
        cur = nxt
    if eval_texts is not None:
        bad = set(find_contaminated([u.text for u in cur], eval_texts, contamination_threshold))
        drop("contaminated", [u for i, u in enumerate(cur) if i in bad])
        cur = [u for i, u in enumerate(cur) if i not in bad]
    if dedupe_threshold is not None:
        keep = set(deduplicate([u.text for u in cur], dedupe_threshold))
        drop("duplicate", [u for i, u in enumerate(cur) if i not in keep])
        cur = [u for i, u in enumerate(cur) if i in keep]
    return FilterReport(cur, rejected)

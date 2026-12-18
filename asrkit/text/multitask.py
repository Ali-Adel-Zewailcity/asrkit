"""Task prompts and time tokens for a single multi-task sequence decoder.

One decoder can transcribe, translate, report the language, emit timestamps or report that nobody
spoke: the tokens it is asked to start with decide which.  This module builds those start sequences,
reads a generated sequence back, and converts times to and from time tokens.  Token *strings* are
used here; map them to ids with a :class:`asrkit.text.Tokenizer`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

__all__ = [
    "START", "END", "TRANSCRIBE", "TRANSLATE", "NO_TIMESTAMPS", "NO_SPEECH",
    "language_token", "time_token", "parse_time_token", "build_task_prefix", "ParsedSequence",
    "parse_task_sequence", "times_to_tokens", "tokens_to_segments",
]

START, END = "<|startoftranscript|>", "<|endoftext|>"
TRANSCRIBE, TRANSLATE = "<|transcribe|>", "<|translate|>"
NO_TIMESTAMPS, NO_SPEECH = "<|notimestamps|>", "<|nospeech|>"


def language_token(code: str) -> str:
    """``"ar" -> "<|ar|>"``."""
    if not code or not code.isalpha():
        raise ValueError("language code must be a non-empty alphabetic string")
    return f"<|{code.lower()}|>"


def _is_language_token(tok: str) -> bool:
    return (tok.startswith("<|") and tok.endswith("|>") and tok[2:-2].isalpha()
            and tok not in {START, END, TRANSCRIBE, TRANSLATE, NO_TIMESTAMPS, NO_SPEECH}
            and tok[2:-2].islower() and len(tok[2:-2]) <= 3)


def time_token(seconds: float, resolution: float = 0.02) -> str:
    """Quantise a time to the nearest ``resolution`` and write it as ``"<|1.24|>"``."""
    if seconds < 0:
        raise ValueError("time must be >= 0")
    if resolution <= 0:
        raise ValueError("resolution must be > 0")
    q = round(seconds / resolution) * resolution
    return f"<|{q:.2f}|>"


def parse_time_token(token: str) -> float | None:
    """``"<|1.24|>" -> 1.24``; ``None`` if ``token`` is not a time token."""
    if token.startswith("<|") and token.endswith("|>"):
        try:
            return float(token[2:-2])
        except ValueError:
            return None
    return None


def build_task_prefix(language: str | None = None, task: str = "transcribe", timestamps: bool = False) -> list[str]:
    """Start sequence that asks for a task.

    ``language=None`` leaves the language token out so the model must predict it (language
    identification with no separate model).  ``task`` is ``"transcribe"`` or ``"translate"``.
    """
    if task not in ("transcribe", "translate"):
        raise ValueError("task must be 'transcribe' or 'translate'")
    out = [START]
    if language is not None:
        out.append(language_token(language))
    out.append(TRANSCRIBE if task == "transcribe" else TRANSLATE)
    if not timestamps:
        out.append(NO_TIMESTAMPS)
    return out


@dataclass
class ParsedSequence:
    """A generated sequence split into what the prompt asked for and what the model wrote."""

    language: str | None = None
    task: str | None = None
    timestamps: bool = True
    no_speech: bool = False
    text_tokens: list = field(default_factory=list)


def parse_task_sequence(tokens: Sequence[str]) -> ParsedSequence:
    """Read control tokens off a token-string sequence; everything else is text."""
    out = ParsedSequence()
    for tok in tokens:
        if tok in (START, END):
            continue
        if tok == TRANSCRIBE:
            out.task = "transcribe"
        elif tok == TRANSLATE:
            out.task = "translate"
        elif tok == NO_TIMESTAMPS:
            out.timestamps = False
        elif tok == NO_SPEECH:
            out.no_speech = True
        elif _is_language_token(tok) and out.language is None and not out.text_tokens:
            out.language = tok[2:-2]
        else:
            out.text_tokens.append(tok)
    return out


def times_to_tokens(segments: Sequence[tuple], resolution: float = 0.02) -> list[str]:
    """``[(start, end, text), ...]`` -> ``<|start|> text <|end|>`` for every segment."""
    out: list[str] = []
    for start, end, text in segments:
        if end < start:
            raise ValueError("segment end before start")
        out += [time_token(start, resolution), text, time_token(end, resolution)]
    return out


def tokens_to_segments(tokens: Sequence[str]) -> list[tuple]:
    """Inverse of :func:`times_to_tokens`: ``[(start, end, text), ...]``.

    A segment still open at the end (no closing time token) is dropped.
    """
    segs, start, buf = [], None, []
    for tok in tokens:
        t = parse_time_token(tok)
        if t is None:
            if start is not None and tok not in (START, END):
                buf.append(tok)
        elif start is None:
            start, buf = t, []
        else:
            segs.append((start, t, " ".join(buf)))
            start, buf = None, []
    return segs

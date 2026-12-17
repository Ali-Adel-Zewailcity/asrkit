"""Vocabularies and tokenizers mapping text to integer ids and back (character- and word-level)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

BLANK, PAD, UNK, BOS, EOS = "<blank>", "<pad>", "<unk>", "<s>", "</s>"
_SPECIALS = {BLANK, PAD, UNK, BOS, EOS}


class Tokenizer:
    """Base class: a token list plus encode/decode. Subclasses define how text is split."""

    kind = "base"

    def __init__(self, tokens: Sequence[str]):
        tokens = list(tokens)
        if len(set(tokens)) != len(tokens):
            raise ValueError("duplicate tokens in vocabulary")
        self.tokens = tokens
        self._index = {t: i for i, t in enumerate(tokens)}

    # ---- vocabulary ------------------------------------------------------
    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: str) -> bool:
        return token in self._index

    def token_to_id(self, token: str) -> int:
        if token in self._index:
            return self._index[token]
        if UNK in self._index:
            return self._index[UNK]
        raise KeyError(f"unknown token {token!r} and no {UNK} in the vocabulary")

    def id_to_token(self, i: int) -> str:
        return self.tokens[i]

    def _special_id(self, name: str):
        return self._index.get(name)

    blank_id = property(lambda self: self._special_id(BLANK))
    pad_id = property(lambda self: self._special_id(PAD))
    unk_id = property(lambda self: self._special_id(UNK))
    bos_id = property(lambda self: self._special_id(BOS))
    eos_id = property(lambda self: self._special_id(EOS))

    # ---- to be provided by subclasses ------------------------------------
    def split(self, text: str) -> list[str]:
        raise NotImplementedError

    def join(self, tokens: Sequence[str]) -> str:
        raise NotImplementedError

    # ---- encode / decode ---------------------------------------------------
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.token_to_id(t) for t in self.split(text)]
        if add_bos:
            ids = [self._index[BOS]] + ids
        if add_eos:
            ids = ids + [self._index[EOS]]
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        toks = [self.tokens[i] for i in ids]
        if skip_special:
            toks = [t for t in toks if t not in _SPECIALS]
        return self.join(toks)

    # ---- persistence ---------------------------------------------------------
    def _config(self) -> dict:
        return {}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"type": self.kind, "tokens": self.tokens, **self._config()},
                                         ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def load(path) -> "Tokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cls = {"char": CharTokenizer, "word": WordTokenizer}[d["type"]]
        return cls._from_dict(d)


def _specials(blank: bool, pad: bool, unk: bool, bos_eos: bool) -> list[str]:
    out = []
    if blank:
        out.append(BLANK)               # id 0: the CTC convention
    if pad:
        out.append(PAD)
    if unk:
        out.append(UNK)
    if bos_eos:
        out += [BOS, EOS]
    return out


class CharTokenizer(Tokenizer):
    """Character-level tokens. Spaces are represented by ``space_token`` (default ``"|"``)."""

    kind = "char"

    def __init__(self, tokens: Sequence[str], space_token: str = "|"):
        super().__init__(tokens)
        self.space_token = space_token

    @classmethod
    def build(cls, texts: Iterable[str], blank: bool = True, pad: bool = False, unk: bool = True,
              bos_eos: bool = False, space_token: str = "|", min_count: int = 1) -> "CharTokenizer":
        """Collect the characters of a corpus (most frequent first), after the special tokens."""
        counts = Counter(c for t in texts for c in t.replace(" ", space_token))
        chars = sorted((c for c, n in counts.items() if n >= min_count and c not in _SPECIALS),
                       key=lambda c: (-counts[c], c))
        return cls(_specials(blank, pad, unk, bos_eos) + chars, space_token)

    def split(self, text: str) -> list[str]:
        return list(text.replace(" ", self.space_token))

    def join(self, tokens: Sequence[str]) -> str:
        return "".join(tokens).replace(self.space_token, " ").strip()

    def _config(self) -> dict:
        return {"space_token": self.space_token}

    @classmethod
    def _from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["tokens"], d.get("space_token", "|"))


class WordTokenizer(Tokenizer):
    """Whitespace-separated word tokens."""

    kind = "word"

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int | None = None, min_count: int = 1,
              blank: bool = False, pad: bool = True, unk: bool = True, bos_eos: bool = True) -> "WordTokenizer":
        counts = Counter(w for t in texts for w in t.split())
        words = [w for w, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                 if n >= min_count and w not in _SPECIALS]
        if max_size is not None:
            words = words[:max_size]
        return cls(_specials(blank, pad, unk, bos_eos) + words)

    def split(self, text: str) -> list[str]:
        return text.split()

    def join(self, tokens: Sequence[str]) -> str:
        return " ".join(tokens)

    @classmethod
    def _from_dict(cls, d: dict) -> "WordTokenizer":
        return cls(d["tokens"])

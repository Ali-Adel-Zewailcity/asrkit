"""Transcript normalisation applied before training and scoring."""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_ARABIC_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",      # alef variants -> bare alef
    "ى": "ي",                                    # alef maqsura -> ya
    "ة": "ه",                                    # ta marbuta -> ha
    "ـ": None,                                   # tatweel (elongation)
})


def strip_diacritics(text: str) -> str:
    """Remove combining marks (accents, Arabic harakat/tashkeel, ...) and the Arabic tatweel."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(c for c in decomposed if unicodedata.category(c) != "Mn" and c != "ـ")
    return unicodedata.normalize("NFC", kept)


def normalize_arabic(text: str) -> str:
    """Unify common Arabic letter variants (alef forms, alef maqsura, ta marbuta) and drop tatweel."""
    return text.translate(_ARABIC_MAP)


def remove_punctuation(text: str, keep: str = "'") -> str:
    """Replace punctuation and symbols with spaces, except the characters in ``keep``."""
    return "".join(" " if (unicodedata.category(c)[0] in "PS" and c not in keep) else c for c in text)


def normalize_text(text: str, lowercase: bool = True, punctuation: bool = True, keep: str = "'",
                   unicode_form: str | None = "NFKC", diacritics: bool = False, arabic: bool = False,
                   collapse_whitespace: bool = True) -> str:
    """Clean a transcript.

    Parameters
    ----------
    lowercase : fold to lower case.
    punctuation : strip punctuation/symbols (characters in ``keep`` survive).
    unicode_form : Unicode normalisation form (``None`` to skip).
    diacritics : strip combining marks (accents, Arabic harakat).
    arabic : unify Arabic letter variants.
    collapse_whitespace : squeeze runs of whitespace and trim.
    """
    if unicode_form:
        text = unicodedata.normalize(unicode_form, text)
    if diacritics:
        text = strip_diacritics(text)
    if arabic:
        text = normalize_arabic(text)
    if lowercase:
        text = text.lower()
    if punctuation:
        text = remove_punctuation(text, keep)
    if collapse_whitespace:
        text = _WS.sub(" ", text).strip()
    return text

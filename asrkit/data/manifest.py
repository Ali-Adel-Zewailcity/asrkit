"""Utterance manifests: JSON-lines and Kaldi-style data directories."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

_AUDIO_KEYS = ("audio_filepath", "audio_path", "audio", "path", "wav")


@dataclass
class Utterance:
    id: str
    audio_path: str
    text: str = ""
    duration: float | None = None
    speaker: str | None = None
    extra: dict = field(default_factory=dict)


def read_manifest(path, root: str | Path | None = None) -> list[Utterance]:
    """Read a JSON-lines manifest (one object per line).

    Recognised keys: ``id``, one of ``audio_filepath``/``audio_path``/``audio``/``path``/``wav``,
    ``text``, ``duration``, ``speaker``. Other keys go to ``Utterance.extra``. Relative audio paths
    are resolved against ``root`` (default: the manifest's folder).
    """
    path = Path(path)
    base = Path(root) if root is not None else path.parent
    known = {"id", "text", "duration", "speaker", *_AUDIO_KEYS}
    utts = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        key = next((k for k in _AUDIO_KEYS if k in d), None)
        if key is None:
            raise ValueError(f"line {n + 1}: no audio path key (expected one of {_AUDIO_KEYS})")
        audio = Path(d[key])
        audio = audio if audio.is_absolute() else base / audio
        utts.append(Utterance(str(d.get("id", audio.stem)), str(audio), d.get("text", ""),
                              d.get("duration"), d.get("speaker"),
                              {k: v for k, v in d.items() if k not in known}))
    return utts


def write_manifest(path, utterances: Iterable[Utterance]) -> None:
    """Write a JSON-lines manifest."""
    with open(path, "w", encoding="utf-8") as f:
        for u in utterances:
            d = {"id": u.id, "audio_filepath": u.audio_path, "text": u.text}
            if u.duration is not None:
                d["duration"] = u.duration
            if u.speaker is not None:
                d["speaker"] = u.speaker
            d.update(u.extra)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def read_kaldi_dir(directory) -> list[Utterance]:
    """Read a Kaldi-style data directory: ``wav.scp`` (``id path``), ``text`` (``id words...``),
    optional ``utt2spk``. Pipe commands in ``wav.scp`` are not supported."""
    d = Path(directory)
    wavs = {}
    for line in (d / "wav.scp").read_text(encoding="utf-8").splitlines():
        if line.strip():
            uid, rest = line.split(None, 1)
            if "|" in rest:
                raise ValueError(f"{uid}: piped wav.scp entries are not supported")
            wavs[uid] = rest.strip()
    texts = {}
    if (d / "text").exists():
        for line in (d / "text").read_text(encoding="utf-8").splitlines():
            if line.strip():
                parts = line.split(None, 1)
                texts[parts[0]] = parts[1] if len(parts) > 1 else ""
    spk = {}
    if (d / "utt2spk").exists():
        for line in (d / "utt2spk").read_text(encoding="utf-8").splitlines():
            if line.strip():
                a, b = line.split()[:2]
                spk[a] = b
    return [Utterance(uid, p, texts.get(uid, ""), None, spk.get(uid)) for uid, p in sorted(wavs.items())]


def write_kaldi_dir(directory, utterances: Iterable[Utterance]) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    utts = sorted(utterances, key=lambda u: u.id)
    (d / "wav.scp").write_text("".join(f"{u.id} {u.audio_path}\n" for u in utts), encoding="utf-8")
    (d / "text").write_text("".join(f"{u.id} {u.text}\n" for u in utts), encoding="utf-8")
    if any(u.speaker for u in utts):
        (d / "utt2spk").write_text("".join(f"{u.id} {u.speaker or u.id}\n" for u in utts), encoding="utf-8")


def fill_durations(utterances: Iterable[Utterance], overwrite: bool = False) -> list[Utterance]:
    """Fill in missing durations by reading audio headers."""
    from ..audio.io import get_audio_info
    out = list(utterances)
    for u in out:
        if overwrite or u.duration is None:
            u.duration = get_audio_info(u.audio_path).duration
    return out


def filter_by_duration(utterances: Iterable[Utterance], min_s: float = 0.0, max_s: float = float("inf")) -> list[Utterance]:
    """Keep utterances whose (known) duration lies in ``[min_s, max_s]``."""
    return [u for u in utterances if u.duration is not None and min_s <= u.duration <= max_s]

"""Datasets and batching, framework-agnostic (plain NumPy; wrap in any deep-learning loader)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import numpy as np

from ..audio.io import load_audio
from .manifest import Utterance


@dataclass
class Sample:
    id: str
    features: np.ndarray                 # (T, D)
    targets: list[int] | None            # token ids (None if no tokenizer)
    text: str


@dataclass
class Batch:
    ids: list[str]
    features: np.ndarray                 # (B, T_max, D), padded
    feature_lengths: np.ndarray          # (B,)
    targets: np.ndarray | None           # (B, L_max), padded
    target_lengths: np.ndarray | None    # (B,)
    texts: list[str]


class SpeechDataset:
    """Indexable dataset: manifest entry -> audio -> (augmentation) -> features (+ token ids).

    Parameters
    ----------
    utterances : list of :class:`Utterance`.
    feature_fn : ``waveform -> (T, D)`` array, e.g. ``FrontEnd().extractor("log_mel")``.
    sample_rate : audio is loaded and resampled to this rate.
    tokenizer : optional; turns text into ``targets``.
    text_fn : optional text normaliser applied before tokenisation.
    wave_augment, feature_augment : optional callables applied to the waveform / feature matrix.
    """

    def __init__(self, utterances: Sequence[Utterance], feature_fn: Callable[[np.ndarray], np.ndarray],
                 sample_rate: int = 16000, tokenizer=None, text_fn: Callable[[str], str] | None = None,
                 wave_augment: Callable[[np.ndarray], np.ndarray] | None = None,
                 feature_augment: Callable[[np.ndarray], np.ndarray] | None = None):
        self.utterances = list(utterances)
        self.feature_fn, self.sample_rate = feature_fn, sample_rate
        self.tokenizer, self.text_fn = tokenizer, text_fn
        self.wave_augment, self.feature_augment = wave_augment, feature_augment

    def __len__(self) -> int:
        return len(self.utterances)

    def __getitem__(self, i: int) -> Sample:
        u = self.utterances[i]
        x, _ = load_audio(u.audio_path, target_fs=self.sample_rate, mono=True, dtype=np.float64)
        if self.wave_augment is not None:
            x = self.wave_augment(x)
        feats = np.asarray(self.feature_fn(x))
        if self.feature_augment is not None:
            feats = self.feature_augment(feats)
        text = self.text_fn(u.text) if self.text_fn else u.text
        targets = self.tokenizer.encode(text) if self.tokenizer is not None else None
        return Sample(u.id, feats, targets, text)

    def __iter__(self) -> Iterator[Sample]:
        for i in range(len(self)):
            yield self[i]


def pad_sequences(seqs: Sequence[np.ndarray], pad_value: float = 0.0, dtype=None):
    """Right-pad arrays that differ only in their first axis -> ``(padded (B, L_max, ...), lengths (B,))``."""
    arrs = [np.asarray(s) for s in seqs]
    if not arrs:
        return np.zeros((0, 0)), np.zeros(0, dtype=int)
    lengths = np.array([len(a) for a in arrs], dtype=int)
    out = np.full((len(arrs), int(lengths.max())) + arrs[0].shape[1:], pad_value, dtype=dtype or arrs[0].dtype)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out, lengths


def collate(samples: Sequence[Sample], feature_pad: float = 0.0, target_pad: int = 0) -> Batch:
    """Pad a list of samples into one :class:`Batch`."""
    feats, flen = pad_sequences([s.features for s in samples], feature_pad)
    if all(s.targets is not None for s in samples):
        tgt, tlen = pad_sequences([np.asarray(s.targets, dtype=np.int64) for s in samples], target_pad)
    else:
        tgt = tlen = None
    return Batch([s.id for s in samples], feats, flen, tgt, tlen, [s.text for s in samples])


def batch_iterator(dataset: SpeechDataset, batch_size: int, shuffle: bool = False, bucket_by_duration: bool = False,
                   drop_last: bool = False, seed: int | None = 0, feature_pad: float = 0.0,
                   target_pad: int = 0) -> Iterator[Batch]:
    """Yield padded batches.

    ``bucket_by_duration`` groups similar-length utterances (needs ``Utterance.duration``) to cut padding;
    with ``shuffle`` the order of the buckets (and, otherwise, of all utterances) is randomised.
    """
    rng = np.random.default_rng(seed)
    n = len(dataset)
    if bucket_by_duration:
        durs = [u.duration if u.duration is not None else 0.0 for u in dataset.utterances]
        order = list(np.argsort(durs, kind="stable"))
    else:
        order = list(rng.permutation(n)) if shuffle else list(range(n))
    groups = [order[i:i + batch_size] for i in range(0, n, batch_size)]
    if drop_last and groups and len(groups[-1]) < batch_size:
        groups.pop()
    if bucket_by_duration and shuffle:
        rng.shuffle(groups)
    for g in groups:
        yield collate([dataset[int(i)] for i in g], feature_pad, target_pad)

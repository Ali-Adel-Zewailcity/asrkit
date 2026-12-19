"""Prompted generation with a codec language model (zero-shot speech synthesis from codec tokens).

A neural codec turns audio into integer codes ``(T, Q)``: ``Q`` codebooks per frame.  A codec language
model writes such codes from text.  Generation is split in two models:

* an **autoregressive** model writes the codes of the *first* codebook one frame at a time, conditioned on
  the phonemes and on the first-codebook codes of a short *acoustic prompt* (a few seconds of a speaker
  the model has never heard).  It decides when to stop by emitting an end token, so the length of the
  speech comes out of the model; the codes are *sampled*, because greedy or beam search tends to loop or to
  produce silence;
* a **non-autoregressive** model then writes codebooks ``2 ... Q`` one codebook at a time, all frames in
  parallel, each conditioned on the phonemes, on *all* codebooks of the prompt and on the codebooks already
  written; here the arg-max is taken.

The prompt carries the voice and the phonemes carry the words, so the same model says new text in the
prompt's voice.  The networks are passed in as plain functions (see below), so no model class is needed.
The design follows the neural codec language model VALL-E.
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

import numpy as np

from ..decoding.sampling import sample_decode

__all__ = ["select_prompt", "ar_training_pair", "NARExample", "nar_training_example", "sum_codebook_embeddings",
           "codec_ar_generate", "codec_nar_generate", "codec_zero_shot_generate"]


def _codes(codes) -> np.ndarray:
    c = np.asarray(codes, dtype=int)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[1] == 0:
        raise ValueError("codes must be a non-empty (T, Q) integer array")
    if c.min() < 0:
        raise ValueError("codes must be non-negative")
    return c


def select_prompt(codes, frame_rate: float, prompt_s: float = 3.0, rng=None) -> tuple:
    """Cut a random ``prompt_s``-second segment out of ``codes`` ``(T, Q)``: ``(prompt, (start, stop))``.

    This builds the acoustic prompt of a training example from the same utterance.  When the utterance is
    shorter than the prompt, the whole utterance is returned.
    """
    c = _codes(codes)
    if frame_rate <= 0 or prompt_s <= 0:
        raise ValueError("frame_rate and prompt_s must be > 0")
    n = min(len(c), max(1, int(round(prompt_s * frame_rate))))
    start = int(np.random.default_rng(rng).integers(0, len(c) - n + 1))
    return c[start:start + n].copy(), (start, start + n)


def ar_training_pair(codes, sos: int, eos: int) -> tuple:
    """Teacher-forcing pair for the autoregressive model: ``(inputs, targets)`` from the first codebook.

    ``targets = c_1, ..., c_T, eos`` and ``inputs = sos, c_1, ..., c_T``: at every position the model sees
    the codes so far and must produce the next one, and finally the end token.  Any prefix of an utterance
    thereby acts as the prompt for the rest.  ``sos`` and ``eos`` must not be valid code ids.
    """
    first = _codes(codes)[:, 0]
    return np.concatenate([[sos], first]), np.concatenate([first, [eos]])


class NARExample(NamedTuple):
    stage: int                 # 1-based codebook to predict, in [2, Q]
    previous: np.ndarray       # (T, stage - 1)  codebooks already known
    target: np.ndarray         # (T,)            codes of that codebook


def nar_training_example(codes, rng=None) -> NARExample:
    """Pick a random codebook ``i`` in ``[2, Q]`` and return its inputs and target for the parallel model."""
    c = _codes(codes)
    if c.shape[1] < 2:
        raise ValueError("the non-autoregressive model needs at least 2 codebooks")
    stage = int(np.random.default_rng(rng).integers(2, c.shape[1] + 1))
    return NARExample(stage, c[:, :stage - 1].copy(), c[:, stage - 1].copy())


def sum_codebook_embeddings(codes, tables: Sequence) -> np.ndarray:
    """Input vectors of the parallel model: add up the embeddings of the known codebooks.

    ``codes`` is ``(T, P)`` (``P`` known codebooks) and ``tables[q]`` the embedding table ``(K, D)`` of
    codebook ``q``; the result ``(T, D)`` is ``sum_q tables[q][codes[:, q]]``.
    """
    c = np.asarray(codes, dtype=int)
    if c.ndim != 2 or c.shape[1] > len(tables):
        raise ValueError(f"codes must be (T, P) with P <= {len(tables)}")
    out = 0.0
    for q in range(c.shape[1]):
        out = out + np.asarray(tables[q], dtype=float)[c[:, q]]
    return out if c.shape[1] else np.zeros((len(c), np.asarray(tables[0]).shape[1]))


def codec_ar_generate(ar_step_fn: Callable, phonemes: Sequence[int], prompt_first_codes: Sequence[int], eos: int,
                      rng=None, max_len: int = 1500, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float = 1.0) -> np.ndarray:
    """Sample first-codebook codes until ``eos``.

    ``ar_step_fn(phonemes, codes_so_far) -> log_probs`` over the ``K`` codes plus ``eos`` (shape ``(K + 1,)``
    with ``eos = K`` by convention); ``codes_so_far`` starts as the prompt's first-codebook codes and grows by
    one per step.  Returns the generated codes only (prompt and ``eos`` excluded).
    """
    phon = tuple(int(p) for p in phonemes)
    out = sample_decode(lambda toks: ar_step_fn(phon, toks), prompt=prompt_first_codes, eos=eos, rng=rng,
                        max_len=max_len, temperature=temperature, top_k=top_k, top_p=top_p)
    return np.array(out, dtype=int)


def codec_nar_generate(nar_step_fn: Callable, phonemes: Sequence[int], prompt_codes, first_codes) -> np.ndarray:
    """Fill in codebooks ``2 ... Q`` greedily, one codebook at a time, all frames in parallel.

    ``nar_step_fn(stage, phonemes, prompt_codes, previous)`` returns log-probabilities ``(T, K)`` for the
    codebook ``stage`` (1-based) of every frame, given the full prompt ``(T_p, Q)`` and the already known
    codebooks ``previous`` ``(T, stage - 1)``.  ``Q`` is the number of codebooks of the prompt.  Returns the
    complete codes ``(T, Q)`` of the generated speech.
    """
    prompt = _codes(prompt_codes)
    first = np.asarray(first_codes, dtype=int)
    if first.ndim != 1:
        raise ValueError("first_codes must be a 1-D array (T,)")
    Q = prompt.shape[1]
    codes = first[:, None]
    phon = tuple(int(p) for p in phonemes)
    for stage in range(2, Q + 1):
        lp = np.asarray(nar_step_fn(stage, phon, prompt, codes), dtype=float)
        if lp.ndim != 2 or lp.shape[0] != len(first):
            raise ValueError(f"nar_step_fn must return (T, K) = ({len(first)}, K) scores; got {lp.shape}")
        codes = np.concatenate([codes, np.argmax(lp, axis=1)[:, None]], axis=1)
    return codes


def codec_zero_shot_generate(ar_step_fn: Callable, nar_step_fn: Callable, phonemes: Sequence[int],
                             prompt_phonemes: Sequence[int], prompt_codes, eos: int, rng=None, max_len: int = 1500,
                             temperature: float = 1.0, top_k: int | None = None, top_p: float = 1.0) -> np.ndarray:
    """Say ``phonemes`` in the voice of ``prompt_codes``: returns the codes ``(T, Q)`` of the new speech.

    The model is shown the prompt's phonemes followed by the new phonemes, plus the prompt's codes, and
    continues the codes: first codebook by sampling, the others by arg-max.  Decode the result with the
    codec decoder to get a waveform (the prompt itself is not part of the output).
    """
    prompt = _codes(prompt_codes)
    all_phonemes = [int(p) for p in prompt_phonemes] + [int(p) for p in phonemes]
    first = codec_ar_generate(ar_step_fn, all_phonemes, prompt[:, 0], eos, rng=rng, max_len=max_len,
                              temperature=temperature, top_k=top_k, top_p=top_p)
    if len(first) == 0:
        return np.zeros((0, prompt.shape[1]), dtype=int)
    return codec_nar_generate(nar_step_fn, all_phonemes, prompt, first)

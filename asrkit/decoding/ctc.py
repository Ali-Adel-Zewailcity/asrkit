"""CTC output decoding: greedy, prefix beam search, and prefix beam search fused with a language model."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from ..sequence.ctc import ctc_log_likelihood


def collapse_repeats(ids: Sequence[int], blank: int = 0) -> list[int]:
    """CTC collapse: merge consecutive repeats, then drop blanks."""
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(int(i))
        prev = i
    return out


def ctc_greedy_decode(log_probs, blank: int = 0) -> list[int]:
    """Best label per frame, then collapse. ``log_probs`` is ``(T, V)`` (log-probabilities or logits)."""
    return collapse_repeats(np.argmax(np.asarray(log_probs), axis=1), blank)


def ctc_prefix_beam_search(log_probs, beam_size: int = 10, blank: int = 0, prune_top_k: int | None = None):
    """Prefix beam search over ``(T, V)`` log-probabilities.

    Sums the probability of every frame-level path that collapses to the same label sequence, which can
    return a different (better) answer than greedy decoding.

    Returns ``[(label_sequence, log_prob), ...]`` best first.
    """
    lp = np.asarray(log_probs, dtype=float)
    T, V = lp.shape
    k = prune_top_k or V
    beams = {(): (0.0, -np.inf)}                     # prefix -> (log P ending in blank, log P ending in non-blank)
    for t in range(T):
        nxt = defaultdict(lambda: [-np.inf, -np.inf])
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            for c in np.argsort(lp[t])[::-1][:k]:
                p = lp[t, c]
                if c == blank:
                    nxt[prefix][0] = np.logaddexp(nxt[prefix][0], total + p)
                    continue
                last = prefix[-1] if prefix else None
                new = prefix + (int(c),)
                if c == last:
                    nxt[new][1] = np.logaddexp(nxt[new][1], pb + p)          # repeat separated by a blank
                    nxt[prefix][1] = np.logaddexp(nxt[prefix][1], pnb + p)   # repeat merged into the same label
                else:
                    nxt[new][1] = np.logaddexp(nxt[new][1], total + p)
        ranked = sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam_size]
        beams = {p: (v[0], v[1]) for p, v in ranked}
    out = [(list(p), float(np.logaddexp(pb, pnb))) for p, (pb, pnb) in beams.items()]
    return sorted(out, key=lambda r: -r[1])


def ctc_sequence_log_prob(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """Total log-probability of a label sequence: the sum over all alignments that collapse to it
    (the CTC forward algorithm)."""
    return ctc_log_likelihood(log_probs, labels, blank)


def ctc_prefix_beam_search_lm(log_probs, lm, beam_size: int = 10, blank: int = 0, lm_weight: float = 0.5,
                              length_bonus: float = 0.0, prune_top_k: int | None = None,
                              use_end_symbol: bool = True):
    """Prefix beam search with a text-only language model added at decoding time (shallow fusion).

    The score of a transcript ``y`` is ``log P_ctc(y | X) + lm_weight * log P_lm(y) + length_bonus * |y|``.
    The language-model term is added every time a prefix is extended by a new label, so it can steer
    the search; ``length_bonus`` offsets the model's preference for short outputs.  CTC alone scores
    every frame from the audio, so it has no model of spelling or of which words follow which.

    ``lm`` provides ``log_prob(history, token)`` and (if ``use_end_symbol``) ``end_log_prob(history)``;
    tokens are the same ids as the columns of ``log_probs``.  Returns ``[(labels, fused_score), ...]``
    best first.
    """
    lp = np.asarray(log_probs, dtype=float)
    if lp.ndim != 2 or lp.shape[0] == 0:
        raise ValueError("log_probs must be a non-empty (T, V) array")
    T, V = lp.shape
    k = prune_top_k or V
    beams = {(): (0.0, -np.inf)}
    lm_term = {(): 0.0}                              # lm_weight * log P_lm(prefix) + length_bonus * len(prefix)

    def ext_lm(prefix, c):
        key = prefix + (c,)
        if key not in lm_term:
            lm_term[key] = lm_term[prefix] + lm_weight * lm.log_prob(list(prefix), c) + length_bonus
        return key

    for t in range(T):
        nxt = defaultdict(lambda: [-np.inf, -np.inf])
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            for c in np.argsort(lp[t])[::-1][:k]:
                c = int(c)
                p = lp[t, c]
                if c == blank:
                    nxt[prefix][0] = np.logaddexp(nxt[prefix][0], total + p)
                    continue
                last = prefix[-1] if prefix else None
                new = ext_lm(prefix, c)
                if c == last:
                    nxt[new][1] = np.logaddexp(nxt[new][1], pb + p)
                    nxt[prefix][1] = np.logaddexp(nxt[prefix][1], pnb + p)
                else:
                    nxt[new][1] = np.logaddexp(nxt[new][1], total + p)
        ranked = sorted(nxt.items(), key=lambda kv: -(np.logaddexp(*kv[1]) + lm_term[kv[0]]))[:beam_size]
        beams = {pre: (v[0], v[1]) for pre, v in ranked}
    out = []
    for pre, (pb, pnb) in beams.items():
        score = float(np.logaddexp(pb, pnb)) + lm_term[pre]
        if use_end_symbol:
            score += lm_weight * lm.end_log_prob(list(pre))
        out.append((list(pre), score))
    return sorted(out, key=lambda r: -r[1])


def rescore_nbest(hypotheses, lm, lm_weight: float = 0.5, length_bonus: float = 0.0, use_end_symbol: bool = True):
    """Re-rank ``[(labels, acoustic_log_prob), ...]`` with ``acoustic + lm_weight * log P_lm + length_bonus * len``.

    Returns ``[(labels, fused_score), ...]`` best first.
    """
    out = []
    for labels, ac in hypotheses:
        labels = [int(t) for t in labels]
        lm_lp = sum(lm.log_prob(labels[:i], t) for i, t in enumerate(labels))
        if use_end_symbol:
            lm_lp += lm.end_log_prob(labels)
        out.append((labels, float(ac) + lm_weight * lm_lp + length_bonus * len(labels)))
    return sorted(out, key=lambda r: -r[1])

"""CTC output decoding: greedy and prefix beam search (acoustic scores only, no language model)."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from ..utils.logmath import logsumexp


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
    lp = np.asarray(log_probs, dtype=float)
    ext = [blank]
    for l in labels:
        ext += [int(l), blank]
    S, T = len(ext), len(lp)
    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = lp[0, blank]
    if S > 1:
        alpha[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            terms = [alpha[t - 1, s]]
            if s >= 1:
                terms.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])
            alpha[t, s] = logsumexp(np.array(terms)) + lp[t, ext[s]]
    return float(logsumexp(alpha[-1, -2:])) if S > 1 else float(alpha[-1, -1])

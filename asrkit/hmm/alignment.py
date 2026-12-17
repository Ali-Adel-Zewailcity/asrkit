"""Forced alignment: when the transcript is known, Viterbi tells where each phone is.

1. Build one left-to-right HMM for the sentence: words -> phones (lexicon) -> N states per phone.
2. Run Viterbi over the whole utterance.
3. Read the best path: every frame gets a phone, every phone gets a start and end frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..utils.logmath import safe_log
from .topology import left_to_right_start, left_to_right_transitions
from .viterbi import viterbi


@dataclass(frozen=True)
class ChainState:
    phone_index: int      # position of the phone in the sentence (distinguishes repeated phones)
    phone: str
    substate: int         # 0..states_per_phone-1


def phones_to_chain(phones: Sequence[str], states_per_phone: int = 3) -> list[ChainState]:
    """Expand a phone sequence into the left-to-right chain of HMM states."""
    return [ChainState(i, p, k) for i, p in enumerate(phones) for k in range(states_per_phone)]


@dataclass
class PhoneSegment:
    phone: str
    start: int            # first frame
    end: int              # one past the last frame

    @property
    def n_frames(self) -> int:
        return self.end - self.start


@dataclass
class ForcedAlignment:
    chain_path: np.ndarray            # (T,) chain-state index per frame
    frame_phones: list[str]           # (T,) phone label per frame
    segments: list[PhoneSegment]
    log_prob: float

    def times(self, hop_s: float):
        """Segments as ``(phone, start_seconds, end_seconds)``."""
        return [(s.phone, s.start * hop_s, s.end * hop_s) for s in self.segments]


def forced_align(log_state_scores, chain: Sequence[ChainState], state_columns: Sequence[int],
                 self_loop: float = 0.5) -> ForcedAlignment:
    """Align frames to a known phone chain.

    ``log_state_scores`` is ``(T, S)`` - the acoustic score of every *distinct* acoustic state
    for every frame (from a GMM bank or a neural network). ``state_columns[i]`` is the column
    of that matrix used by chain position ``i`` (so repeated phones share parameters).
    """
    scores = np.asarray(log_state_scores, dtype=float)
    N = len(chain)
    if scores.shape[0] < N:
        raise ValueError(f"{scores.shape[0]} frames cannot cover {N} states (each needs >= 1 frame)")
    log_obs = scores[:, list(state_columns)]
    res = viterbi(safe_log(left_to_right_start(N)), safe_log(left_to_right_transitions(N, self_loop)),
                  log_obs, final_states=N - 1)
    frame_phones = [chain[q].phone for q in res.path]
    segs: list[PhoneSegment] = []
    start = 0
    for t in range(1, len(res.path) + 1):
        if t == len(res.path) or chain[res.path[t]].phone_index != chain[res.path[start]].phone_index:
            segs.append(PhoneSegment(chain[res.path[start]].phone, start, t))
            start = t
    return ForcedAlignment(res.path, frame_phones, segs, res.log_prob)

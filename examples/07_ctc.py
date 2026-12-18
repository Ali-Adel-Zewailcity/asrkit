"""Lecture 7: CTC - collapse rule, alignments, the lattice, the loss, greedy vs best transcript, LM fusion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.sequence import (collapse, count_ctc_alignments, ctc_align, ctc_forward, ctc_loss, ctc_min_frames,
                             ctc_log_likelihood, enumerate_ctc_alignments)
from asrkit.decoding import ctc_greedy_decode, ctc_prefix_beam_search, ctc_prefix_beam_search_lm
from asrkit.text import NgramLM

E, S, A, L, M = 0, 1, 2, 3, 4                       # blank and the letters of "salaam"
name = {E: "e", S: "s", A: "a", L: "l", M: "m"}
show = lambda p: " ".join(name[i] for i in p)

print("Activity 2 - collapse (merge repeats, then drop blanks):")
for p in ([S, S, A, E], [A, E, A], [E, S, E, A, L, E, A, A, M, E]):
    print("  ", show(p), "->", show(collapse(p)))
salaam = [S, A, L, A, A, M]
print("shortest alignment of salaam needs", ctc_min_frames(salaam), "frames (U + R = 6 + 1)")

P = np.array([[.2, .7, .1], [.5, .2, .3], [.2, .1, .7]])          # columns: blank, s, a
lp = np.log(P)
paths = enumerate_ctc_alignments(3, [1, 2])
print("\nActivity 3 - alignments of 'sa' over 3 frames:", count_ctc_alignments(3, [1, 2]))
for p in paths:
    print("  ", ["e", "s", "a"][p[0]], ["e", "s", "a"][p[1]], ["e", "s", "a"][p[2]], round(float(np.exp(lp[range(3), list(p)].sum())), 3))
print("P(sa|X) =", round(float(np.exp(ctc_log_likelihood(lp, [1, 2]))), 4), "| loss =", round(ctc_loss(lp, [1, 2]), 2))
print("lattice alpha (rows e s e a e):\n", np.round(np.exp(ctc_forward(lp, [1, 2])).T, 3))
print("P(aa|X) =", round(float(np.exp(ctc_log_likelihood(lp, [2, 2]))), 4))
path, best = ctc_align(lp, [1, 2])
print("best path:", ["e", "s", "a"][path[0]], ["e", "s", "a"][path[1]], ["e", "s", "a"][path[2]], round(float(np.exp(best)), 3),
      "=", round(float(np.exp(best) / 0.56) * 100), "% of the total")

two = np.log(np.array([[.6, .4], [.6, .4]]))
print("\nActivity 4 - greedy:", ctc_greedy_decode(two), "| best transcript:", ctc_prefix_beam_search(two)[0][0],
      round(float(np.exp(ctc_prefix_beam_search(two)[0][1])), 2))

lm = NgramLM(4, order=2).fit([[1, 2]] * 5)
acoustic = np.log(np.array([[.05, .50, .40, .05], [.05, .45, .45, .05]]))
print("\nshallow fusion: acoustic only ->", ctc_prefix_beam_search(acoustic)[0][0],
      "| with LM ->", ctc_prefix_beam_search_lm(acoustic, lm, lm_weight=1.0)[0][0])

"""Lecture 4: the salaam HMM - forward trellis, alignments, underflow, brute force."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.hmm import *
from _lecture_models import salaam_hmm

h = salaam_hmm()
X = ["h", "v", "h", "v"]
lo = h.log_obs(X)
fwd = forward(h.log_pi, h.log_A, lo, final_states=1)
print(format_trellis(fwd.alpha, h.states, X, title="Forward trellis alpha_t(j)"))
print("P(X|lambda) = alpha_4(a) =", round(fwd.likelihood, 4))
print("\nThe race: every alignment that ends in /a/")
for path in ([0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]):
    print("  ", "".join(h.states[q] for q in path), round(float(np.exp(h.joint_log_prob(path, X))), 4))
total, best, best_lp, n = brute_force(h.log_pi, h.log_A, lo, final_states=1)
print("brute-force total:", round(float(np.exp(total)), 4), "over", n, "alignments")
print("\nalignments for a 3 s sentence (T=300, N=120): %.1e" % count_alignments(300, 120))
print("underflow: np.prod([0.01]*300) =", np.prod([0.01] * 300), "| log version =", np.sum(np.log([0.01] * 300)))

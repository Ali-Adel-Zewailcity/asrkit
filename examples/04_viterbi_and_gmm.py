"""Lecture 5: Viterbi, forced alignment, Gaussians and mixtures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.hmm import *
from _lecture_models import salaam_hmm
from asrkit.gmm import DiagonalGMM, gaussian_pdf, kmeans

h = salaam_hmm()
X = ["h", "v", "h", "v"]
v = viterbi(h.log_pi, h.log_A, h.log_obs(X), final_states=1)
print(format_trellis(v.delta, h.states, X, title="Viterbi trellis delta_t(j)"))
print("best path:", "".join(h.states[q] for q in v.path), "P* =", round(v.prob, 4),
      "| share of total:", round(v.prob / 0.0704, 2))

print("\nWhich vowel? F1 = 500 Hz")
print("  /i/ mu=300 sigma=50 :", f"{gaussian_pdf(500, 300, 50):.2e}", "\n  /a/ mu=750 sigma=100:", f"{gaussian_pdf(500, 750, 100):.2e}")

rng = np.random.default_rng(0)
f1 = np.concatenate([rng.normal(730, 50, 600), rng.normal(1030, 50, 400)])
gmm = DiagonalGMM.fit_data(f1, 2, rng=1)
print("\nTwo-bump /a/ (men + children): means", gmm.means.ravel().round(0), "weights", gmm.weights.round(2))
print("human k-means centres:", kmeans([1,2,3,4,5,6,12,13,14,15], [1, 4]).centers.ravel())

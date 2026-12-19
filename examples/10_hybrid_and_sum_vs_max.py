"""Lecture 10 recap: one HMM, three scorers; sum to train, max to decode; how many alignments there are."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.acoustic import HybridScorer, state_priors
from asrkit.features import FrontEnd
from asrkit.hmm import count_alignments, forward, left_to_right_start, left_to_right_transitions, viterbi
from asrkit.sequence import ctc_align, ctc_log_likelihood, transducer_align, transducer_log_likelihood
from asrkit.utils import best_path_share, log_normalize, safe_log

print("alignments of 9 states over 300 frames:", f"{count_alignments(300, 9):.2e}")
print("2 s of audio ->", FrontEnd().mfcc(np.random.default_rng(0).normal(scale=0.1, size=32000)).shape, "(frames, 39 MFCC)")

# hybrid DNN-HMM: a network gives P(state | x); dividing by the prior gives a score the HMM can use
rng = np.random.default_rng(0)
S, T = 3, 12
W = rng.normal(size=(5, S))
net = lambda X: X @ W                                                # stand-in for a trained frame classifier
priors = state_priors([[0, 0, 1, 1, 1, 2]], S)
scorer = HybridScorer(net, priors, from_logits=True)
X = rng.normal(size=(T, 5))
log_obs = scorer.log_likelihoods(X)
A, pi = left_to_right_transitions(S, 0.6), left_to_right_start(S)
v = viterbi(safe_log(pi), safe_log(A), log_obs)
f = forward(safe_log(pi), safe_log(A), log_obs)
print("\nhybrid scorer -> (T, S):", log_obs.shape, "| Viterbi path:", v.path.tolist())
print("forward (sum) %.3f  >=  Viterbi (max) %.3f ; best path carries %.1f%% of the total"
      % (f.log_likelihood, v.log_prob, 100 * best_path_share(f.log_likelihood, v.log_prob)))

# sum to train, max to decode: CTC and the transducer have both
lp = np.log(np.array([[0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [0.2, 0.1, 0.7]]))
path, best = ctc_align(lp, [1, 2])
total = ctc_log_likelihood(lp, [1, 2])
print("\nCTC  'sa': best path", path.tolist(), "P* = %.3f, total = %.3f, share = %.0f%%" % (np.exp(best), np.exp(total), 100 * best_path_share(total, best)))
grid = log_normalize(rng.normal(size=(4, 3, 4)), axis=-1)
sym, tbest = transducer_align(grid, [1, 2])
print("transducer: best grid path", sym.tolist(), "share = %.0f%%" % (100 * best_path_share(transducer_log_likelihood(grid, [1, 2]), tbest)))

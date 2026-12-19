import numpy as np
import pytest

from asrkit.acoustic import IsolatedWordRecognizer
from asrkit.hmm import forward, viterbi
from asrkit.utils import best_path_share, safe_log


class TableWord:
    """A word model with a fixed ``(T, N)`` score table, a left-to-right chain and a flat final state."""

    def __init__(self, A, log_obs):
        self.A = np.asarray(A, dtype=float)
        self.log_obs = safe_log(log_obs)
        self.pi = np.array([1.0] + [0.0] * (len(self.A) - 1))

    def score(self, obs):
        return forward(safe_log(self.pi), safe_log(self.A), self.log_obs).log_likelihood

    def viterbi_score(self, obs):
        return viterbi(safe_log(self.pi), safe_log(self.A), self.log_obs).log_prob


def test_sum_and_max_can_rank_words_differently():
    # Word A: probability concentrated on one alignment.  Word B: spread over several alignments.
    A_word = TableWord([[0.5, 0.5], [0.0, 1.0]], np.array([[1.0, 1.0], [0.9, 0.05], [0.05, 0.9]]))
    B_word = TableWord([[0.5, 0.5], [0.0, 1.0]], np.array([[0.7, 0.7], [0.6, 0.6], [0.6, 0.6]]))
    rec = IsolatedWordRecognizer({"A": A_word, "B": B_word})
    best_forward, f = rec.recognize(None, method="forward")
    best_viterbi, v = rec.recognize(None, method="viterbi")
    assert (best_forward, best_viterbi) == ("B", "A")
    for w in "AB":
        assert v[w] <= f[w] + 1e-12                                      # max path <= sum of paths
    assert best_path_share(f["A"], v["A"]) > best_path_share(f["B"], v["B"])


def test_best_path_share_basic_cases():
    assert abs(best_path_share(np.log(0.56), np.log(0.245)) - 0.4375) < 1e-12
    assert best_path_share(-3.0, -3.0) == 1.0
    assert best_path_share(-np.inf, -np.inf) == 0.0
    with pytest.raises(ValueError):
        best_path_share(-3.0, -2.0)                       # one path cannot outweigh the sum

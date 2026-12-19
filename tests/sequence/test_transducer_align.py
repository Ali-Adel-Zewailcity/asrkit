from itertools import combinations

import numpy as np
import pytest

from asrkit.sequence import (ctc_align, ctc_log_likelihood, transducer_align, transducer_log_likelihood)
from asrkit.utils import best_path_share, log_normalize


def grid(seed, T, U, V):
    return log_normalize(np.random.default_rng(seed).normal(size=(T, U + 1, V)), axis=-1)


def all_path_scores(lp, labels, blank=0):
    T, U1, _ = lp.shape
    U = U1 - 1
    out = {}
    for steps in combinations(range(T - 1 + U), U):
        t = u = 0
        s, sym = 0.0, []
        for k in range(T - 1 + U):
            if k in steps:
                s += lp[t, u, labels[u]]
                sym.append(labels[u])
                u += 1
            else:
                s += lp[t, u, blank]
                sym.append(blank)
                t += 1
        s += lp[t, u, blank]
        sym.append(blank)
        out[tuple(sym)] = s
    return out


@pytest.mark.parametrize("T,labels", [(1, []), (3, [1]), (4, [2, 2]), (5, [1, 3, 2]), (2, [1, 2, 1])])
def test_align_equals_best_brute_force_path(T, labels):
    lp = grid(10 + T + len(labels), T, len(labels), 4)
    sym, best = transducer_align(lp, labels)
    scores = all_path_scores(lp, labels)
    assert best == pytest.approx(max(scores.values()))
    assert scores[tuple(sym)] == pytest.approx(best)
    assert [s for s in sym if s != 0] == list(labels)
    assert len(sym) == T + len(labels) and sym[-1] == 0


def test_best_path_never_exceeds_total():
    lp = grid(4, 6, 3, 5)
    labels = [1, 2, 3]
    _, best = transducer_align(lp, labels)
    total = transducer_log_likelihood(lp, labels)
    assert best <= total + 1e-12
    assert 0.0 < best_path_share(total, best) <= 1.0


def test_sum_to_train_max_to_decode_for_ctc_and_transducer():
    """The same pair of quantities exists for CTC: forward sum and Viterbi max."""
    lp = np.log(np.array([[0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [0.2, 0.1, 0.7]]))
    path, best = ctc_align(lp, [1, 2])
    assert list(path) == [1, 0, 2]
    assert np.exp(best) == pytest.approx(0.245)
    assert np.exp(ctc_log_likelihood(lp, [1, 2])) == pytest.approx(0.56)
    assert best_path_share(ctc_log_likelihood(lp, [1, 2]), best) == pytest.approx(0.245 / 0.56)


def test_align_input_validation():
    with pytest.raises(ValueError):
        transducer_align(grid(0, 3, 2, 4), [1])             # grid has 3 label rows but one label needs 2

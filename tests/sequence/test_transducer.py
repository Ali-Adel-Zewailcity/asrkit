import numpy as np
import pytest

from asrkit.sequence import (count_transducer_alignments, sequence_cross_entropy, transducer_backward,
                             transducer_brute_force_log_prob, transducer_forward, transducer_log_likelihood,
                             transducer_loss, transducer_loss_and_grad)
from asrkit.utils import log_normalize


def grid(seed, T, U, V):
    return log_normalize(np.random.default_rng(seed).normal(size=(T, U + 1, V)), axis=-1)


@pytest.mark.parametrize("T,labels", [(1, []), (3, [1]), (4, [2, 2]), (5, [1, 3, 2]), (2, [1, 2, 1])])
def test_grid_equals_brute_force(T, labels):
    lp = grid(T + len(labels), T, len(labels), 4)
    assert transducer_log_likelihood(lp, labels) == pytest.approx(transducer_brute_force_log_prob(lp, labels))


def test_path_count():
    assert count_transducer_alignments(4, 2) == 10
    assert count_transducer_alignments(1, 3) == 1       # one frame: write all labels then the closing blank
    with pytest.raises(ValueError):
        count_transducer_alignments(0, 1)


def test_backward_matches_forward():
    lp = grid(1, 5, 3, 4)
    lab = [1, 2, 3]
    assert transducer_backward(lp, lab)[0, 0] == pytest.approx(transducer_log_likelihood(lp, lab))


def test_repeated_letter_needs_no_blank():
    lp = grid(2, 2, 2, 3)                                # T = 2 is enough for "a a" (CTC would need 3)
    assert np.isfinite(transducer_loss(lp, [1, 1]))


def test_gradient_finite_differences():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(4, 3, 4))
    lab = [2, 2]
    loss, g = transducer_loss_and_grad(z, lab)
    assert loss == pytest.approx(transducer_loss(log_normalize(z, axis=-1), lab))
    num = np.zeros_like(z)
    for i in np.ndindex(*z.shape):
        o = z[i]
        z[i] = o + 1e-6
        a = transducer_loss(log_normalize(z, axis=-1), lab)
        z[i] = o - 1e-6
        b = transducer_loss(log_normalize(z, axis=-1), lab)
        z[i] = o
        num[i] = (a - b) / 2e-6
    assert np.abs(g - num).max() < 1e-6


def test_validation():
    lp = grid(4, 3, 2, 4)
    with pytest.raises(ValueError):
        transducer_log_likelihood(lp, [1])               # wrong number of label rows
    with pytest.raises(ValueError):
        transducer_log_likelihood(lp, [0, 1])            # blank inside labels
    with pytest.raises(ValueError):
        transducer_log_likelihood(lp[0], [1, 2])


def test_cross_entropy():
    z = np.zeros((2, 3, 5))
    y = np.array([[1, 2, 3], [4, 0, 0]])
    assert sequence_cross_entropy(z, y) == pytest.approx(np.log(5))
    assert sequence_cross_entropy(z, y, lengths=[3, 1]) == pytest.approx(np.log(5))
    z2 = np.full((1, 2, 3), -50.0)
    z2[0, 0, 1] = z2[0, 1, 2] = 50.0
    assert sequence_cross_entropy(z2, np.array([[1, 2]])) == pytest.approx(0.0, abs=1e-9)
    assert sequence_cross_entropy(z2, np.array([[1, 2]]), label_smoothing=0.1) > 1.0
    assert sequence_cross_entropy(z2, np.array([[1, 9]]), ignore_index=9) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        sequence_cross_entropy(z, y, label_smoothing=1.0)

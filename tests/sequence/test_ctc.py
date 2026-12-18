import numpy as np
import pytest

from asrkit.hmm import forward, viterbi
from asrkit.sequence import (collapse, count_ctc_alignments, ctc_align, ctc_backward, ctc_brute_force_log_prob,
                             ctc_forward, ctc_is_feasible, ctc_log_likelihood, ctc_loss, ctc_loss_and_grad,
                             ctc_loss_batch, ctc_min_frames, ctc_posteriors, ctc_topology,
                             enumerate_ctc_alignments, extend_labels)
from asrkit.utils import log_normalize

P3 = np.array([[0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [0.2, 0.1, 0.7]])   # columns: blank, s, a
S, A = 1, 2


def rand_lp(rng, T, V):
    return log_normalize(rng.normal(size=(T, V)), axis=1)


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        o = x[i]
        x[i] = o + eps
        a = f(x)
        x[i] = o - eps
        b = f(x)
        x[i] = o
        g[i] = (a - b) / (2 * eps)
    return g


def test_collapse_order_matters():
    assert collapse([A, 0, A]) == [A, A]
    assert collapse([A, A]) == [A]
    assert collapse([0, S, 0, A, 3, 0, 3, 3, 0]) == [S, A, 3, 3]
    assert collapse([S, S, A, 0]) == [S, A]


def test_min_frames_and_feasibility():
    assert ctc_min_frames([1, 2, 3]) == 3
    assert ctc_min_frames([1, 1]) == 3
    assert ctc_min_frames([]) == 0
    assert ctc_is_feasible(8, [1, 2, 3, 2, 4, 4, 5]) and not ctc_is_feasible(7, [1, 2, 3, 2, 4, 4, 5])
    assert ctc_is_feasible(3, [A, A]) and not ctc_is_feasible(2, [A, A])


def test_extend_labels():
    assert extend_labels([5, 6]).tolist() == [0, 5, 0, 6, 0]
    assert extend_labels([]).tolist() == [0]
    with pytest.raises(ValueError):
        extend_labels([0, 1])


def test_known_values_two_letter_example():
    lp = np.log(P3)
    assert np.exp(ctc_log_likelihood(lp, [S, A])) == pytest.approx(0.56)
    assert count_ctc_alignments(3, [S, A]) == 5
    assert np.exp(ctc_log_likelihood(lp, [A, A])) == pytest.approx(0.035)       # only a, blank, a
    assert ctc_loss(lp, [S, A]) == pytest.approx(-np.log(0.56))


@pytest.mark.parametrize("labels", [[1], [1, 2], [1, 1], [2, 1, 2], [1, 2, 2], []])
def test_lattice_equals_brute_force(labels):
    rng = np.random.default_rng(len(labels))
    lp = rand_lp(rng, 7, 4)
    assert ctc_log_likelihood(lp, labels) == pytest.approx(ctc_brute_force_log_prob(lp, labels))
    assert len(enumerate_ctc_alignments(7, labels)) == count_ctc_alignments(7, labels)


def test_infeasible_gives_inf_loss_and_zero_grad():
    lp = rand_lp(np.random.default_rng(0), 2, 3)
    assert ctc_loss(lp, [1, 1]) == np.inf
    loss, g = ctc_loss_and_grad(lp, [1, 1])
    assert loss == np.inf and not g.any()
    with pytest.raises(ValueError):
        ctc_posteriors(lp, [1, 1])
    with pytest.raises(ValueError):
        ctc_align(lp, [1, 1])


def test_forward_backward_agree_at_every_frame():
    lp = rand_lp(np.random.default_rng(1), 9, 5)
    lab = [1, 3, 3, 2]
    a, b = ctc_forward(lp, lab), ctc_backward(lp, lab)
    ext = extend_labels(lab)
    total = ctc_log_likelihood(lp, lab)
    from asrkit.utils import logsumexp
    for t in range(9):
        assert logsumexp(a[t] + b[t] - lp[t, ext]) == pytest.approx(total)


def test_equals_generic_hmm_forward_and_viterbi():
    lp = rand_lp(np.random.default_rng(2), 8, 4)
    lab = [2, 1, 1, 3]
    top = ctc_topology(lab)
    obs = lp[:, top.states]
    f = forward(top.log_pi, top.log_A, obs, final_states=top.final_states)
    assert f.log_likelihood == pytest.approx(ctc_log_likelihood(lp, lab))
    v = viterbi(top.log_pi, top.log_A, obs, final_states=top.final_states)
    _, best = ctc_align(lp, lab)
    assert best == pytest.approx(v.log_prob)


def test_posteriors_rows_sum_to_one():
    lp = rand_lp(np.random.default_rng(3), 10, 5)
    g = ctc_posteriors(lp, [1, 2, 2])
    assert np.allclose(g.sum(axis=1), 1.0)
    assert g[:, 4].max() < 1e-12                       # a symbol that is not in the transcript


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8, 4))
    lab = [1, 1, 3]
    _, g = ctc_loss_and_grad(x, lab)
    ng = num_grad(lambda z: ctc_loss(log_normalize(z, axis=1), lab), x.copy())
    assert np.abs(g - ng).max() < 1e-6
    lp = rand_lp(rng, 8, 4)
    _, g2 = ctc_loss_and_grad(lp, lab, from_logits=False)
    ng2 = num_grad(lambda z: ctc_loss(z, lab), lp.copy())
    assert np.abs(g2 - ng2).max() < 1e-6


def test_align_collapses_to_labels_and_is_best_path():
    lp = rand_lp(np.random.default_rng(5), 7, 3)
    path, best = ctc_align(lp, [1, 2])
    assert collapse(path) == [1, 2]
    paths = enumerate_ctc_alignments(7, [1, 2])
    assert best == pytest.approx(max(lp[np.arange(7), list(p)].sum() for p in paths))


def test_best_path_can_lose_to_total():
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert np.exp(ctc_log_likelihood(lp, [1])) == pytest.approx(0.64)
    assert np.exp(ctc_log_likelihood(lp, [])) == pytest.approx(0.36)


def test_batch_loss():
    rng = np.random.default_rng(6)
    lp = np.stack([rand_lp(rng, 8, 4) for _ in range(3)])
    il = [8, 6, 2]
    tg = np.array([[1, 2, 0], [3, 3, 1], [1, 1, 0]])
    tl = [2, 3, 2]                                     # third is infeasible (2 frames, "1 1" needs 3)
    per = ctc_loss_batch(lp, il, tg, tl, reduction="none")
    assert per[0] == pytest.approx(ctc_loss(lp[0], [1, 2]))
    assert per[2] == np.inf
    assert ctc_loss_batch(lp, il, tg, tl, reduction="sum", zero_infinity=True) == pytest.approx(per[:2].sum())
    assert ctc_loss_batch(lp, il, tg, tl, zero_infinity=True) == pytest.approx(np.mean(np.where(np.isinf(per), 0, per) / tl))
    with pytest.raises(ValueError):
        ctc_loss_batch(lp, il, tg, tl, reduction="x")


def test_validation():
    lp = rand_lp(np.random.default_rng(7), 4, 3)
    with pytest.raises(ValueError):
        ctc_log_likelihood(lp, [5])
    with pytest.raises(ValueError):
        ctc_log_likelihood(lp[:0], [1])
    with pytest.raises(ValueError):
        ctc_log_likelihood(lp, [1], blank=3)


def test_empty_transcript_is_all_blanks():
    lp = rand_lp(np.random.default_rng(8), 5, 3)
    assert ctc_log_likelihood(lp, []) == pytest.approx(lp[:, 0].sum())


def test_long_sequence_does_not_underflow():
    rng = np.random.default_rng(9)
    lp = rand_lp(rng, 600, 6)
    ll = ctc_log_likelihood(lp, [1, 2, 3, 4, 5])
    assert np.isfinite(ll) and ll < -50

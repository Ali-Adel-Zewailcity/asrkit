import numpy as np
import pytest

from asrkit.acoustic import FrameScorer, HybridScorer, scaled_log_likelihoods, state_priors
from asrkit.hmm import forward, left_to_right_start, left_to_right_transitions, viterbi
from asrkit.utils import log_normalize, safe_log


def test_state_priors_counts_and_smoothing():
    lp = state_priors([[0, 0, 1], [1, 2]], n_states=4, smoothing=0.0)
    assert np.allclose(np.exp(lp), [2 / 5, 2 / 5, 1 / 5, 0.0])
    smooth = state_priors([[0, 0, 1], [1, 2]], n_states=4, smoothing=1.0)
    assert np.isclose(np.exp(smooth).sum(), 1.0) and np.all(np.isfinite(smooth))


def test_state_priors_validation():
    with pytest.raises(ValueError):
        state_priors([[0, 3]], n_states=3)
    with pytest.raises(ValueError):
        state_priors([[]], n_states=3, smoothing=0.0)
    with pytest.raises(ValueError):
        state_priors([[0]], n_states=0)


def test_scaled_likelihood_is_bayes_correction():
    """posterior / prior equals likelihood / evidence, so per frame it differs from p(x|s) by a constant."""
    rng = np.random.default_rng(0)
    S, V, T = 3, 5, 12
    prior = log_normalize(rng.normal(size=S))
    B = np.exp(log_normalize(rng.normal(size=(S, V)), axis=1))            # b_s(v) = P(v | s)
    x = rng.integers(0, V, size=T)
    joint = safe_log(B[:, x].T) + prior                                    # (T, S): log P(v, s)
    log_post = log_normalize(joint, axis=1)                                # log P(s | v)
    scaled = scaled_log_likelihoods(log_post, prior)
    log_b = safe_log(B[:, x].T)
    offset = scaled - log_b
    assert np.allclose(offset, offset[:, :1])                              # one constant per frame
    A = left_to_right_transitions(S, 0.6)
    pi = left_to_right_start(S)
    v_exact = viterbi(safe_log(pi), safe_log(A), log_b)
    v_scaled = viterbi(safe_log(pi), safe_log(A), scaled)
    assert np.array_equal(v_exact.path, v_scaled.path)                     # same alignment
    f_exact = forward(safe_log(pi), safe_log(A), log_b).log_likelihood
    f_scaled = forward(safe_log(pi), safe_log(A), scaled).log_likelihood
    assert f_scaled - f_exact == pytest.approx(offset[:, 0].sum())


def test_prior_scale_zero_leaves_posteriors():
    lp = log_normalize(np.random.default_rng(1).normal(size=(4, 3)), axis=1)
    pr = log_normalize(np.array([0.1, 0.5, 2.0]))
    assert np.allclose(scaled_log_likelihoods(lp, pr, prior_scale=0.0), lp)
    with pytest.raises(ValueError):
        scaled_log_likelihoods(lp, pr[:2])


def test_hybrid_scorer_follows_frame_scorer_protocol():
    W = np.random.default_rng(2).normal(size=(6, 4))
    prior = state_priors([[0, 1, 2, 3, 3]], 4)
    scorer = HybridScorer(lambda X: X @ W, prior, from_logits=True)       # a linear "network" on logits
    assert isinstance(scorer, FrameScorer)
    X = np.random.default_rng(3).normal(size=(7, 6))
    out = scorer.log_likelihoods(X)
    assert out.shape == (7, 4)
    assert np.allclose(out, log_normalize(X @ W, axis=1) - prior)
    X0 = X.copy()
    scorer.log_likelihoods(X)
    assert np.array_equal(X, X0)                                          # inputs untouched
    bad = HybridScorer(lambda X: X[:, 0], prior)
    with pytest.raises(ValueError):
        bad.log_likelihoods(X)

import numpy as np
import pytest

from asrkit.decoding import sample_decode, sample_from_log_probs

LP = np.log(np.array([0.5, 0.3, 0.15, 0.05]))


def draws(n=5000, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return np.bincount([sample_from_log_probs(LP, rng, **kw) for _ in range(n)], minlength=4) / n


def test_plain_sampling_follows_the_distribution():
    assert np.allclose(draws(), [0.5, 0.3, 0.15, 0.05], atol=0.03)


def test_temperature_sharpens_and_flattens():
    assert draws(temperature=0.3)[0] > 0.8
    assert draws(temperature=3.0)[0] < 0.4
    assert sample_from_log_probs(LP, 0, temperature=0) == 0


def test_top_k_and_top_p_restrict_the_support():
    assert set(np.nonzero(draws(top_k=2))[0]) == {0, 1}
    assert np.allclose(draws(top_k=2)[:2], [0.5 / 0.8, 0.3 / 0.8], atol=0.03)     # renormalised
    assert set(np.nonzero(draws(top_p=0.8))[0]) == {0, 1}          # 0.5 + 0.3 reaches 0.8
    assert set(np.nonzero(draws(top_p=0.5))[0]) == {0}
    assert set(np.nonzero(draws(top_k=10, top_p=1.0))[0]) == {0, 1, 2, 3}


def test_input_validation_and_determinism():
    for kw in ({"temperature": -1}, {"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.5}):
        with pytest.raises(ValueError):
            sample_from_log_probs(LP, 0, **kw)
    with pytest.raises(ValueError):
        sample_from_log_probs(np.zeros((2, 2)), 0)
    assert sample_from_log_probs(LP, 5) == sample_from_log_probs(LP, 5)


def counting_model(length, vocab=4):
    """Always continues 0, 1, 2, ... and stops (token ``vocab``) after ``length`` new tokens."""
    def step(tokens):
        lp = np.full(vocab + 1, -np.inf)
        n_new = len(tokens) - 2                                    # prompt has 2 tokens
        lp[vocab if n_new >= length else (tokens[-1] + 1) % vocab] = 0.0
        return lp
    return step


def test_sample_decode_stops_at_eos_and_excludes_prompt():
    out = sample_decode(counting_model(5), prompt=[0, 1], eos=4, rng=0)
    assert out == [2, 3, 0, 1, 2]
    assert sample_decode(counting_model(5), [0, 1], eos=4, rng=0, max_len=3) == [2, 3, 0]


def test_sample_decode_suppress_and_seed():
    flat = lambda toks: np.log(np.full(5, 0.2))
    a = sample_decode(flat, [0], eos=4, rng=1, max_len=30, suppress=[2])
    assert 2 not in a and a == sample_decode(flat, [0], eos=4, rng=1, max_len=30, suppress=[2])
    assert a != sample_decode(flat, [0], eos=4, rng=2, max_len=30, suppress=[2])

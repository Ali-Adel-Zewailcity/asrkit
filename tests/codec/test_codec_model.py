import numpy as np
import pytest

from asrkit.codec import CodecConfig, NeuralCodec
from asrkit.neural import CodecNetConfig

SMALL = CodecConfig(net=CodecNetConfig(channels=4, dim=8), codebook_size=16, n_codebooks=3)


def wave(n, seed=0):
    return np.random.default_rng(seed).normal(scale=0.1, size=n)


def test_rates_of_the_default_configuration():
    c = NeuralCodec(CodecConfig(), rng=0)
    assert c.frame_rate == 75 and c.samples_per_frame == 320
    assert c.raw_bit_rate == 384_000 and c.bit_rate() == 6000 and c.bit_rate(2) == 1500


def test_encode_decode_shapes_and_lengths():
    c = NeuralCodec(SMALL, rng=1)
    x = wave(3001)
    ids = c.encode(x)
    assert ids.shape == (int(np.ceil(3001 / 320)), 3) and ids.min() >= 0 and ids.max() < 16
    assert c.decode(ids).shape == (ids.shape[0] * 320,)
    assert c.reconstruct(x).shape == x.shape
    assert c.encode(x, n_codebooks=1).shape == (ids.shape[0], 1)
    assert np.array_equal(c.encode(x, n_codebooks=2), ids[:, :2])
    assert c.decode(ids[:, :1], n_samples=100).shape == (100,)
    with pytest.raises(ValueError):
        c.decode(ids, n_samples=10 ** 6)


def test_deterministic_and_input_unchanged():
    x = wave(1500, 2)
    x0 = x.copy()
    a, b = NeuralCodec(SMALL, rng=3).encode(x), NeuralCodec(SMALL, rng=3).encode(x)
    assert np.array_equal(a, b) and np.array_equal(x, x0)


def test_fitted_codebooks_lower_the_quantisation_error():
    from asrkit.codec import rvq_encode
    c = NeuralCodec(CodecConfig(net=CodecNetConfig(channels=4, dim=8), codebook_size=8, n_codebooks=2), rng=4)
    x = wave(24000, 5)
    Z = c.latents(x)
    before = rvq_encode(Z, c.codebooks).errors[-1]
    c.fit_codebooks([x], rng=0)
    after = rvq_encode(Z, c.codebooks).errors[-1]
    assert after < before


def test_config_and_codebook_count_validation():
    with pytest.raises(ValueError):
        CodecConfig(codebook_size=1)
    with pytest.raises(ValueError):
        NeuralCodec(SMALL, codebooks=[np.zeros((16, 8))])

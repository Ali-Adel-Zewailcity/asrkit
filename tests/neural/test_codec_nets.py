import numpy as np
import pytest

from asrkit.neural import (CodecNetConfig, codec_decoder, codec_downsampling, codec_encoder, conv_transpose1d, elu,
                           init_codec_decoder, init_codec_encoder)

SMALL = dict(channels=4, dim=8)


def test_elu_values():
    assert np.allclose(elu([-1.0, 0.0, 2.0]), [np.expm1(-1.0), 0.0, 2.0])
    assert np.isfinite(elu([-1e4, 1e4])).all()


def test_conv_transpose_matches_definition():
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(5, 3)), rng.normal(size=(6, 3, 2)), rng.normal(size=2)
    y = conv_transpose1d(x, w, b, stride=2)
    ref = np.zeros(((5 - 1) * 2 + 6, 2))
    for t in range(5):
        for k in range(6):
            ref[t * 2 + k] += x[t] @ w[k]
    assert np.allclose(y, ref + b)
    assert conv_transpose1d(x, w, stride=2, trim=(1, 1)).shape == (len(ref) - 2, 2)


def test_conv_transpose_length_rule_and_validation():
    x, w = np.ones((7, 2)), np.ones((10, 2, 2))                 # K = 2 * stride
    assert conv_transpose1d(x, w, stride=5, trim=(2, 3)).shape == (35, 2)
    with pytest.raises(ValueError):
        conv_transpose1d(x, w, stride=0)
    with pytest.raises(ValueError):
        conv_transpose1d(x, np.ones((10, 3, 2)), stride=5)
    with pytest.raises(ValueError):
        conv_transpose1d(x, w, stride=5, trim=(100, 0))


def test_downsampling_factor_and_frame_count():
    assert codec_downsampling((2, 4, 5, 8)) == 320            # 24 000 samples per second -> 75 frames
    cfg = CodecNetConfig(**SMALL)
    enc = init_codec_encoder(0, cfg)
    for n in (1, 319, 320, 321, 1000, 24000):
        assert codec_encoder(np.zeros(n), enc, cfg).shape == (int(np.ceil(n / 320)), 8)


def test_decoder_returns_frames_times_factor_samples():
    cfg = CodecNetConfig(**SMALL)
    dec = init_codec_decoder(1, cfg)
    for T in (1, 3, 11):
        y = codec_decoder(np.random.default_rng(T).normal(size=(T, 8)), dec, cfg)
        assert y.shape == (T * 320,) and np.isfinite(y).all()


@pytest.mark.parametrize("strides", [(2, 3), (4,), (1, 2)])
def test_other_strides(strides):
    cfg = CodecNetConfig(channels=4, dim=5, strides=strides, n_lstm_layers=1)
    x = np.random.default_rng(2).normal(size=137)
    z = codec_encoder(x, init_codec_encoder(0, cfg), cfg)
    f = codec_downsampling(strides)
    assert z.shape == (int(np.ceil(137 / f)), 5)
    assert codec_decoder(z, init_codec_decoder(1, cfg), cfg).shape == (len(z) * f,)


def test_deterministic_and_no_input_mutation():
    cfg = CodecNetConfig(**SMALL)
    x = np.random.default_rng(3).normal(size=900)
    x0 = x.copy()
    a = codec_encoder(x, init_codec_encoder(7, cfg), cfg)
    b = codec_encoder(x, init_codec_encoder(7, cfg), cfg)
    assert np.array_equal(a, b) and np.array_equal(x, x0)


def test_causal_encoder_ignores_the_future_but_the_default_does_not():
    x = np.random.default_rng(4).normal(size=3200)
    y = x.copy()
    y[1920:] += 5.0                                           # change everything from frame 6 on (1920 = 6 * 320)
    for causal in (True, False):
        cfg = CodecNetConfig(causal=causal, **SMALL)
        enc = init_codec_encoder(0, cfg)
        za, zb = codec_encoder(x, enc, cfg), codec_encoder(y, enc, cfg)
        same_before = np.allclose(za[:6], zb[:6])
        assert same_before == causal


def test_causal_decoder_ignores_future_frames():
    cfg = CodecNetConfig(causal=True, **SMALL)
    dec = init_codec_decoder(0, cfg)
    z = np.random.default_rng(5).normal(size=(8, 8))
    z2 = z.copy()
    z2[5:] += 3.0
    a, b = codec_decoder(z, dec, cfg), codec_decoder(z2, dec, cfg)
    assert np.allclose(a[:5 * 320], b[:5 * 320]) and not np.allclose(a, b)


def test_bad_inputs():
    cfg = CodecNetConfig(**SMALL)
    with pytest.raises(ValueError):
        codec_encoder(np.zeros(0), init_codec_encoder(0, cfg), cfg)
    with pytest.raises(ValueError):
        codec_decoder(np.zeros((3, 5)), init_codec_decoder(0, cfg), cfg)
    with pytest.raises(ValueError):
        CodecNetConfig(strides=())

import numpy as np
import pytest

from asrkit.neural import (kernel_span_s, ConformerConfig, algorithmic_latency_s, batch_norm_infer, bilstm_forward, causal_mask,
                           chunk_mask, conformer_block, conformer_encoder, conv1d, conv_output_length,
                           conv_subsample, count_parameters, ctc_budget, depthwise_conv1d, frame_rate_hz,
                           frame_stack_subsample, frames_in_window, glu, init_attention_params,
                           init_conformer_block, init_conformer_encoder, init_conv_subsampling,
                           init_joint_network, init_lstm_params, init_prediction_network, joint_grid,
                           joint_log_probs, kernel_span_s, layer_cost, layer_norm, lstm_forward,
                           max_ctc_subsampling, multi_head_attention, padding_mask, prediction_network,
                           receptive_field, rel_multi_head_attention, rel_shift,
                           relative_positional_encoding, scaled_dot_product_attention, sigmoid,
                           sinusoidal_positions, softmax, subsampled_length, swish, window_mask)
from asrkit.sequence import ctc_min_frames


def test_ops():
    assert sigmoid(np.array([-1000.0, 0.0, 1000.0])).tolist() == [0.0, 0.5, 1.0]
    assert swish(np.array([0.0]))[0] == 0.0
    x = np.array([[1.0, 2.0, 3.0, 4.0]])
    assert glu(x)[0, 0] == pytest.approx(1.0 * sigmoid(3.0))
    with pytest.raises(ValueError):
        glu(np.ones((1, 3)))
    y = layer_norm(np.random.default_rng(0).normal(size=(5, 8)) * 3 + 2)
    assert np.allclose(y.mean(-1), 0, atol=1e-9) and np.allclose(y.var(-1), 1, atol=1e-3)
    assert np.allclose(softmax(np.random.default_rng(1).normal(size=(3, 4))).sum(-1), 1)
    assert batch_norm_infer(np.array([2.0]), 2.0, 1.0)[0] == pytest.approx(0.0)


def test_conv_matches_direct_loops():
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(11, 3)), rng.normal(size=(5, 3, 4))
    y = conv1d(x, w, stride=1, padding="same")
    xp = np.pad(x, ((2, 2), (0, 0)))
    ref = np.stack([sum(xp[t + k] @ w[k] for k in range(5)) for t in range(11)])
    assert np.allclose(y, ref)
    assert conv1d(x, w, stride=2, padding="same").shape == (6, 4)
    assert conv1d(x, w, padding="valid").shape == (7, 4)
    assert conv_output_length(11, 5, 1, 0) == 7


def test_causal_conv_ignores_the_future():
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(20, 4)), rng.normal(size=(7, 4))
    y = depthwise_conv1d(x, w, padding="causal")
    x2 = x.copy()
    x2[12:] += 5
    assert np.allclose(depthwise_conv1d(x2, w, padding="causal")[:12], y[:12])
    assert not np.allclose(depthwise_conv1d(x2, w, padding="same")[:12], depthwise_conv1d(x, w, padding="same")[:12])


def test_receptive_field_and_kernel_span():
    assert receptive_field([(3, 1), (3, 1)]) == (5, 1)
    assert receptive_field([(3, 2), (3, 2)]) == (7, 4)
    assert kernel_span_s(32, 0.04) == pytest.approx(1.28)


def test_masks():
    assert causal_mask(3).tolist() == [[True, False, False], [True, True, False], [True, True, True]]
    m = chunk_mask(6, 2)
    assert m[0].tolist() == [True, True, False, False, False, False]
    assert m[3].tolist() == [True, True, True, True, False, False]
    assert chunk_mask(6, 2, left_chunks=0)[3].tolist() == [False, False, True, True, False, False]
    assert chunk_mask(6, 2, left_chunks=1)[5].tolist() == [False, False, True, True, True, True]
    assert window_mask(5, 1, 1)[2].tolist() == [False, True, True, True, False]
    assert padding_mask([2, 3]).tolist() == [[True, True, False], [True, True, True]]
    assert algorithmic_latency_s(1, 0.04) == 0.0
    assert algorithmic_latency_s(8, 0.04) == pytest.approx(0.28)
    assert algorithmic_latency_s(8, 0.04, kind="mean") == pytest.approx(0.14)


def test_attention_basics_and_masking():
    rng = np.random.default_rng(2)
    q = rng.normal(size=(4, 6))
    out, w = scaled_dot_product_attention(q, q, q)
    assert np.allclose(w.sum(-1), 1)
    out, w = scaled_dot_product_attention(q, q, q, causal_mask(4))
    assert np.allclose(np.triu(w, 1), 0) and np.allclose(w[0], [1, 0, 0, 0])
    out, w = scaled_dot_product_attention(q, q, q, np.zeros((4, 4), dtype=bool))
    assert not w.any() and not out.any()


def test_self_attention_without_positions_ignores_order():
    rng = np.random.default_rng(3)
    p = init_attention_params(0, 8, 2)
    x = rng.normal(size=(6, 8))
    perm = rng.permutation(6)
    y, _ = multi_head_attention(x, p, 2)
    yp, _ = multi_head_attention(x[perm], p, 2)
    assert np.allclose(y[perm], yp)                      # permuting frames only permutes the outputs
    pe = sinusoidal_positions(6, 8)
    ys, _ = multi_head_attention(x + pe, p, 2)
    ysp, _ = multi_head_attention(x[perm] + pe, p, 2)      # same content, new order, positions stay put
    assert not np.allclose(ys[perm], ysp)


def test_cross_attention_shapes():
    p = init_attention_params(0, 8, 2)
    out, w = multi_head_attention(np.ones((3, 8)), p, 2, context=np.random.default_rng(0).normal(size=(5, 8)))
    assert out.shape == (3, 8) and w.shape == (2, 3, 5)


def test_rel_shift_picks_distance():
    T = 5
    x = np.tile(np.arange(2 * T - 1), (T, 1))
    r = rel_shift(x)
    for i in range(T):
        for j in range(T):
            assert r[i, j] == T - 1 - i + j
    pe = relative_positional_encoding(T, 8)
    assert pe.shape == (2 * T - 1, 8)
    assert np.allclose(pe[T - 1], [0, 1] * 4)            # distance 0: sin 0 = 0, cos 0 = 1


def test_relative_attention_is_shift_invariant():
    """Scores depend on distance only: the same content window gives the same output anywhere in a clip."""
    rng = np.random.default_rng(4)
    p = init_attention_params(1, 8, 2, relative=True)
    seg = rng.normal(size=(5, 8))
    pad = rng.normal(size=(4, 8))
    y1, _ = rel_multi_head_attention(seg, p, 2)
    mask = np.zeros((9, 9), dtype=bool)
    mask[4:, 4:] = True                                  # the segment sees only itself
    full = np.concatenate([pad, seg])
    y2, _ = rel_multi_head_attention(full, p, 2, mask)
    assert np.allclose(y1, y2[4:])


def test_lstm_and_bilstm():
    rng = np.random.default_rng(5)
    f, b = init_lstm_params(0, 4, 6), init_lstm_params(1, 4, 6)
    x = rng.normal(size=(9, 4))
    y = bilstm_forward(x, f, b)
    assert y.shape == (9, 12)
    # forward half at frame t does not depend on later frames, backward half does
    x2 = x.copy()
    x2[7:] += 3
    y2 = bilstm_forward(x2, f, b)
    assert np.allclose(y[:7, :6], y2[:7, :6]) and not np.allclose(y[:7, 6:], y2[:7, 6:])
    out, (h, c) = lstm_forward(x, f)
    assert np.allclose(out[-1], h)


def test_subsampling_arithmetic():
    assert subsampled_length(1000, [(3, 2, 1), (3, 2, 1)]) == 250
    assert frame_rate_hz(0.01, 4) == pytest.approx(25.0)
    assert frames_in_window(30, 0.01, 2) == 1500
    x = np.random.default_rng(0).normal(size=(101, 8))
    assert conv_subsample(x, init_conv_subsampling(0, 8, 6, 2)).shape == (26, 6)
    assert frame_stack_subsample(x, 3).shape == (34, 24)


def test_ctc_budget_cases():
    assert ctc_budget(1000, 4, 120, 8) == (250, 128, True)
    assert ctc_budget(1000, 8, 120, 8) == (125, 128, False)
    assert ctc_budget(1000, 8, 40, 3).ok
    assert ctc_budget(1000, 8, 2, 0).ok                  # subword tokens fit again
    lab = list(range(1, 51))
    f = max_ctc_subsampling(1000, lab)
    assert ctc_budget(1000, f, 50).ok and not ctc_budget(1000, f + 1, 50).ok
    assert max_ctc_subsampling(10, lab) == 0
    assert ctc_min_frames(lab) == 50


def test_layer_cost_scaling():
    assert layer_cost("cnn", 2000, 64) == 2 * layer_cost("cnn", 1000, 64)
    assert layer_cost("bilstm", 2000, 64) == 2 * layer_cost("bilstm", 1000, 64)
    a1, a2 = layer_cost("attention", 1000, 64), layer_cost("attention", 2000, 64)
    assert 3.0 < a2 / a1 <= 4.0
    with pytest.raises(ValueError):
        layer_cost("x", 1, 1)


@pytest.mark.parametrize("kw", [dict(causal=True), dict(chunk_size=4, left_chunks=1)])
def test_causal_and_chunked_conformer_do_not_see_beyond_the_allowed_context(kw):
    cfg = ConformerConfig(d_model=16, n_heads=2, d_ff=32, kernel_size=5, **kw)
    p = init_conformer_block(0, cfg)
    rng = np.random.default_rng(6)
    x = rng.normal(size=(16, 16))
    y = conformer_block(x, p, cfg)
    x2 = x.copy()
    x2[12:] += np.random.default_rng(60).normal(size=(4, 16)) * 3     # a constant shift would be removed by LayerNorm
    y2 = conformer_block(x2, p, cfg)
    assert np.allclose(y[:12], y2[:12])                  # frames 0..11 sit in chunks that end before frame 12
    free = cfg.with_(causal=False, chunk_size=None)
    assert not np.allclose(conformer_block(x, p, free)[:12], conformer_block(x2, p, free)[:12])


def test_conformer_ablation_switches_change_parameters_and_output():
    base = ConformerConfig(d_model=16, n_heads=2, d_ff=32, kernel_size=5)
    x = np.random.default_rng(7).normal(size=(10, 16))
    n_base = count_parameters(init_conformer_block(0, base))
    no_conv = base.with_(use_conv=False)
    one_ff = base.with_(macaron=False)
    assert count_parameters(init_conformer_block(0, no_conv)) < n_base
    assert count_parameters(init_conformer_block(0, one_ff)) < n_base
    for cfg in (no_conv, one_ff, base.with_(activation="relu"), base.with_(relative_positions=False)):
        y = conformer_block(x, init_conformer_block(0, cfg), cfg)
        assert y.shape == x.shape and np.isfinite(y).all()
    with pytest.raises(ValueError):
        ConformerConfig(d_model=10, n_heads=3)


def test_conformer_encoder_shapes_and_determinism():
    cfg = ConformerConfig(d_model=16, n_heads=2, d_ff=32, kernel_size=5)
    p = init_conformer_encoder(0, cfg, 2, in_dim=6)
    x = np.random.default_rng(8).normal(size=(40, 6))
    y = conformer_encoder(x, p, cfg)
    assert y.shape == (10, 16)
    assert np.allclose(y, conformer_encoder(x, p, cfg))
    y_abs = conformer_encoder(x, init_conformer_encoder(0, cfg.with_(relative_positions=False), 2, 6),
                              cfg.with_(relative_positions=False))
    assert y_abs.shape == y.shape


def test_prediction_network_never_sees_audio_and_joint_grid():
    rng = np.random.default_rng(9)
    pp = init_prediction_network(0, 6, 5, 7)
    jp = init_joint_network(1, 4, 7, 8, 6)
    pred = prediction_network(pp, [2, 3, 3])
    assert pred.shape == (4, 7)
    assert np.allclose(pred[:2], prediction_network(pp, [2])[:2])        # prefix property
    enc = rng.normal(size=(5, 4))
    g = joint_grid(jp, enc, pred)
    assert g.shape == (5, 4, 6) and np.allclose(np.exp(g).sum(-1), 1)
    assert np.allclose(g[2, 1], joint_log_probs(jp, enc[2], pred[1]))

import numpy as np
import pytest

from asrkit.codec import (NeuralCodec, CodecConfig, ar_training_pair, codec_ar_generate, codec_nar_generate,
                          codec_zero_shot_generate, nar_training_example, select_prompt, sum_codebook_embeddings)
from asrkit.neural import CodecNetConfig

K, Q = 8, 4
EOS = K


def codes(T=40, seed=0):
    return np.random.default_rng(seed).integers(0, K, size=(T, Q))


def one_hot_lp(k, size):
    lp = np.full(size, -np.inf)
    lp[k] = 0.0
    return lp


def test_select_prompt_is_a_three_second_slice_of_the_same_utterance():
    c = codes(300)
    p, (a, b) = select_prompt(c, frame_rate=75, prompt_s=3.0, rng=0)
    assert p.shape == (225, Q) and b - a == 225 and np.array_equal(p, c[a:b])
    assert select_prompt(c, 75, 3.0, rng=0)[1] == (a, b)                      # same seed, same slice
    short, span = select_prompt(codes(10), 75, 3.0, rng=0)
    assert len(short) == 10 and span == (0, 10)
    p[:] = -1
    assert c.min() >= 0                                                        # a copy, not a view
    with pytest.raises(ValueError):
        select_prompt(c, 0)


def test_ar_training_pair_is_teacher_forcing_on_the_first_codebook():
    c = codes(6)
    x, y = ar_training_pair(c, sos=K + 1, eos=EOS)
    assert x.tolist() == [K + 1] + c[:, 0].tolist() and y.tolist() == c[:, 0].tolist() + [EOS]
    assert len(x) == len(y) == 7


def test_nar_example_stage_and_targets():
    c = codes(20, 1)
    stages = set()
    for seed in range(60):
        ex = nar_training_example(c, rng=seed)
        stages.add(ex.stage)
        assert ex.previous.shape == (20, ex.stage - 1) and np.array_equal(ex.target, c[:, ex.stage - 1])
        assert np.array_equal(ex.previous, c[:, :ex.stage - 1])
    assert stages == {2, 3, 4}                                               # the first codebook is the AR model's job
    with pytest.raises(ValueError):
        nar_training_example(c[:, :1])


def test_sum_of_codebook_embeddings():
    rng = np.random.default_rng(2)
    tables = [rng.normal(size=(K, 5)) for _ in range(Q)]
    c = codes(7, 3)
    out = sum_codebook_embeddings(c[:, :3], tables)
    assert out.shape == (7, 5)
    assert np.allclose(out, tables[0][c[:, 0]] + tables[1][c[:, 1]] + tables[2][c[:, 2]])
    assert np.allclose(sum_codebook_embeddings(c[:, :0], tables), 0.0)
    with pytest.raises(ValueError):
        sum_codebook_embeddings(np.zeros((3, 9), dtype=int), tables)


def test_ar_generation_continues_the_prompt_and_stops_at_eos():
    seen = []

    def ar(phonemes, so_far):
        seen.append((phonemes, so_far))
        n_new = len(so_far) - 3                                              # prompt has 3 codes
        return one_hot_lp(EOS if n_new >= 4 else (so_far[-1] + 1) % K, K + 1)

    out = codec_ar_generate(ar, [5, 6], prompt_first_codes=[1, 2, 3], eos=EOS, rng=0)
    assert out.tolist() == [4, 5, 6, 7] and out.dtype.kind == "i"
    assert seen[0] == ((5, 6), (1, 2, 3))                                    # sees phonemes and the prompt codes
    assert len(codec_ar_generate(ar, [5], [1, 2, 3], EOS, rng=0, max_len=2)) == 2


def test_nar_generation_fills_codebooks_two_to_q_in_order():
    calls = []

    def nar(stage, phonemes, prompt, previous):
        calls.append((stage, previous.shape))
        return np.stack([one_hot_lp((int(f) + stage) % K, K) for f in previous[:, 0]])

    prompt = codes(12, 4)
    first = np.array([0, 3, 7])
    out = codec_nar_generate(nar, [1, 2], prompt, first)
    assert out.shape == (3, Q) and np.array_equal(out[:, 0], first)
    for s in range(2, Q + 1):
        assert np.array_equal(out[:, s - 1], (first + s) % K)
    assert calls == [(2, (3, 1)), (3, (3, 2)), (4, (3, 3))]
    with pytest.raises(ValueError):
        codec_nar_generate(lambda *a: np.zeros((2, K)), [1], prompt, first)


def test_zero_shot_generation_puts_prompt_phonemes_first_and_returns_target_codes_only():
    seen = {}

    def ar(phonemes, so_far):
        seen["ar_phonemes"] = phonemes
        return one_hot_lp(EOS if len(so_far) >= 6 else 2, K + 1)

    def nar(stage, phonemes, prompt, previous):
        seen["prompt_shape"] = prompt.shape
        return np.stack([one_hot_lp(stage, K) for _ in range(len(previous))])

    prompt = codes(4, 5)
    out = codec_zero_shot_generate(ar, nar, phonemes=[7, 8], prompt_phonemes=[1, 2, 3], prompt_codes=prompt, eos=EOS,
                                   rng=0)
    assert seen["ar_phonemes"] == (1, 2, 3, 7, 8) and seen["prompt_shape"] == (4, Q)
    assert out.shape == (2, Q)                                               # 6 codes in total, 4 came from the prompt
    assert out[:, 0].tolist() == [2, 2] and out[:, 3].tolist() == [4, 4]
    empty = codec_zero_shot_generate(lambda p, s: one_hot_lp(EOS, K + 1), nar, [1], [], prompt, EOS, rng=0)
    assert empty.shape == (0, Q)


def test_end_to_end_with_the_codec_decoder():
    """Generated codes can be handed straight to the codec decoder."""
    codec = NeuralCodec(CodecConfig(net=CodecNetConfig(channels=4, dim=8), codebook_size=K, n_codebooks=Q), rng=0)
    prompt = codec.encode(np.random.default_rng(1).normal(scale=0.1, size=1280))              # 4 frames
    ar = lambda ph, so_far: one_hot_lp(EOS if len(so_far) >= 7 else 1, K + 1)
    nar = lambda st, ph, pr, prev: np.stack([one_hot_lp(0, K)] * len(prev))
    new = codec_zero_shot_generate(ar, nar, [9], [4], prompt, EOS, rng=0)
    wav = codec.decode(new)
    assert new.shape == (3, Q) and wav.shape == (3 * 320,)

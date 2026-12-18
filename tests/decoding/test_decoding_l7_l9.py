import numpy as np
import pytest

from asrkit.decoding import (beam_search_attention, collapse_repeats, ctc_greedy_decode, ctc_prefix_beam_search,
                             ctc_prefix_beam_search_lm, ctc_sequence_log_prob, detect_language,
                             greedy_attention_decode, rescore_nbest, transcribe_long, transducer_beam_search,
                             transducer_greedy_decode)
from asrkit.neural import (init_joint_network, init_prediction_network, joint_grid, make_transducer_fns,
                           prediction_network)
from asrkit.sequence import ctc_log_likelihood, transducer_log_likelihood
from asrkit.text import NgramLM
from asrkit.utils import log_normalize


def rand_lp(seed, T, V):
    return log_normalize(np.random.default_rng(seed).normal(size=(T, V)), axis=1)


def test_existing_sequence_log_prob_still_matches():
    lp = rand_lp(0, 6, 4)
    assert ctc_sequence_log_prob(lp, [1, 2]) == ctc_log_likelihood(lp, [1, 2])


def test_greedy_is_best_path_not_best_transcript():
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert ctc_greedy_decode(lp) == []
    best = ctc_prefix_beam_search(lp, beam_size=5)[0]
    assert best[0] == [1] and np.exp(best[1]) == pytest.approx(0.64)


def test_prefix_beam_matches_lattice_scores():
    lp = rand_lp(1, 6, 4)
    for labels, score in ctc_prefix_beam_search(lp, beam_size=200):
        assert score == pytest.approx(ctc_log_likelihood(lp, labels))


class UniformLM:
    def log_prob(self, history, token):
        return float(np.log(0.25))

    def end_log_prob(self, history):
        return 0.0


def test_lm_fusion_with_zero_weight_equals_plain_search():
    lp = rand_lp(2, 6, 4)
    plain = ctc_prefix_beam_search(lp, beam_size=200)
    fused = ctc_prefix_beam_search_lm(lp, UniformLM(), beam_size=200, lm_weight=0.0)
    assert [p[0] for p in plain] == [f[0] for f in fused]
    assert [p[1] for p in plain] == pytest.approx([f[1] for f in fused])


def test_lm_fusion_score_formula_and_reordering():
    lm = NgramLM(4, order=2).fit([[1, 2], [1, 2], [1, 2]])
    # token ids 1..3 are labels (0 is blank, outside the LM vocabulary of ids 0..3: keep labels < 4)
    lp = np.log(np.array([[0.05, 0.50, 0.40, 0.05],
                          [0.05, 0.40, 0.50, 0.05]]))
    plain = ctc_prefix_beam_search(lp, beam_size=50)[0][0]
    fused = ctc_prefix_beam_search_lm(lp, lm, beam_size=50, lm_weight=2.0)
    for labels, score in fused:
        ac = ctc_log_likelihood(lp, labels)
        want = ac + 2.0 * lm.sequence_log_prob(labels)
        assert score == pytest.approx(want)
    assert fused[0][0] == [1, 2]
    assert isinstance(plain, list)
    with pytest.raises(ValueError):
        ctc_prefix_beam_search_lm(np.zeros((0, 3)), lm)


def test_length_bonus_and_rescoring():
    lm = NgramLM(4, order=1).fit([[1, 2, 3]])
    hyps = [([1], -1.0), ([1, 2, 3], -1.5)]
    out = rescore_nbest(hyps, lm, lm_weight=1.0)
    assert {tuple(l) for l, _ in out} == {(1,), (1, 2, 3)}
    for labels, s in out:
        ac = dict((tuple(l), a) for l, a in hyps)[tuple(labels)]
        assert s == pytest.approx(ac + lm.sequence_log_prob(labels))
    out2 = rescore_nbest(hyps, lm, lm_weight=0.0, length_bonus=10.0)
    assert out2[0][0] == [1, 2, 3]


def _nets(V=5):
    pp = init_prediction_network(0, V, 4, 6)
    jp = init_joint_network(1, 3, 6, 7, V)
    return pp, jp, make_transducer_fns(pp, jp)


def test_transducer_beam_scores_equal_lattice_scores():
    pp, jp, (pf, jf) = _nets()
    enc = np.random.default_rng(3).normal(size=(4, 3))
    res = transducer_beam_search(enc, pf, jf, beam_size=10_000, max_symbols_per_step=2)
    checked = 0
    for labels, score in res:
        if len(labels) <= 2:
            grid = joint_grid(jp, enc, prediction_network(pp, labels))
            assert score == pytest.approx(transducer_log_likelihood(grid, labels))
            checked += 1
    assert checked >= 10


def test_transducer_greedy_and_beam_agree_when_model_is_confident():
    V = 4
    script = {0: 1, 1: 0, 2: 2, 3: 0}                     # frame -> label it "hears"

    def predict_fn(state, token):
        return (state or ()) + (token,), (state or ()) + (token,)

    def joint_fn(enc_t, vec):
        t = int(enc_t[0])
        n_written = len(vec) - 1
        emitted_here = n_written - sum(1 for f in range(t) if script[f] != 0)
        lp = np.full(V, -20.0)
        if script[t] != 0 and emitted_here == 0:
            lp[script[t]] = 0.0
        else:
            lp[0] = 0.0
        return lp

    enc = np.arange(4, dtype=float)[:, None]
    assert transducer_greedy_decode(enc, predict_fn, joint_fn) == [1, 2]
    assert transducer_beam_search(enc, predict_fn, joint_fn, beam_size=3)[0][0] == [1, 2]
    with pytest.raises(ValueError):
        transducer_greedy_decode(enc, predict_fn, joint_fn, max_symbols_per_step=0)


def test_attention_decoding_greedy_beam_and_suppress():
    EOS, V = 3, 4
    table = {(): [0.1, 0.6, 0.2, 0.1], (1,): [0.1, 0.1, 0.5, 0.3], (1, 2): [0.0, 0.0, 0.1, 0.9]}

    def step(tokens):
        p = np.array(table.get(tokens[1:], [0, 0, 0, 1.0]), dtype=float) + 1e-12
        return np.log(p / p.sum())

    assert greedy_attention_decode(step, [9], EOS) == [1, 2]
    best = beam_search_attention(step, [9], EOS, beam_size=4)
    assert best[0][0] == [1, 2]
    assert best[0][1] == pytest.approx(np.log(0.6) + np.log(0.5) + np.log(0.9), abs=1e-6)
    assert greedy_attention_decode(step, [9], EOS, suppress=[1]) != [1, 2]
    assert greedy_attention_decode(step, [9], EOS, max_len=1) == [1]


def test_detect_language():
    lp = np.log(np.array([0.05, 0.5, 0.3, 0.1, 0.05]))
    best, probs = detect_language(lp, [1, 2])
    assert best == 1 and sum(probs.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        detect_language(lp, [])


def test_longform_fixed_vs_seek():
    fs = 100
    x = np.zeros(70 * fs)
    words = [(i * 1.0 + 0.5, f"w{i}") for i in range(65)]          # one word per second

    def window_fn(chunk, offset):
        segs = []
        for t, w in words:
            if offset <= t < offset + 30:
                s = t - offset
                if s + 1.0 <= 30 - 0.0:                       # the model drops a word cut by the window edge
                    segs.append((s, s + 0.9, w))
        return segs

    fixed, st_f = transcribe_long(x, fs, window_fn, strategy="fixed")
    seek, st_s = transcribe_long(x, fs, window_fn, strategy="seek")
    assert st_f == [0.0, 30.0, 60.0]
    assert [s.text for s in fixed] != [f"w{i}" for i in range(65)]          # boundary word lost
    assert [s.text for s in seek] == [f"w{i}" for i in range(65)]           # seek recovers it
    assert all(b.start > a.start for a, b in zip(seek, seek[1:]))
    with pytest.raises(ValueError):
        transcribe_long(x, fs, window_fn, strategy="x")
    assert transcribe_long(np.zeros(0), fs, window_fn)[0] == []


def test_longform_pads_last_window_to_full_length():
    seen = []
    transcribe_long(np.ones(45 * 10), 10, lambda c, o: seen.append(len(c)) or [], window_s=30)
    assert seen == [300, 300]

import numpy as np
import pytest

from asrkit.codec import (commitment_loss, ema_update_codebook, init_ema_state, nearest_codeword, rvq_capacity,
                          rvq_commitment_loss, rvq_decode, rvq_encode, sample_n_codebooks, train_codebook,
                          train_rvq_codebooks, vector_quantize, vq_backward, vq_decode, vq_encode)


def brute_nearest(z, c):
    return np.array([int(np.argmin([np.sum((zi - cj) ** 2) for cj in c])) for zi in z])


def test_nearest_matches_brute_force_and_roundtrip():
    rng = np.random.default_rng(0)
    z, c = rng.normal(size=(50, 6)), rng.normal(size=(16, 6))
    ids = nearest_codeword(z, c)
    assert np.array_equal(ids, brute_nearest(z, c))
    assert np.array_equal(vq_encode(z, c), ids)
    assert np.array_equal(vq_decode(ids, c), c[ids])
    res = vector_quantize(z, c)
    assert np.allclose(res.error, np.linalg.norm(z - c[ids], axis=1))


def test_single_vector_ties_and_validation():
    c = np.array([[0.0, 0.0], [2.0, 0.0]])
    assert nearest_codeword([1.0, 0.0], c).tolist() == [0]              # tie -> lowest index
    with pytest.raises(ValueError):
        nearest_codeword(np.zeros((3, 2)), np.zeros((4, 5)))
    with pytest.raises(ValueError):
        vq_decode([5], c)


def test_trained_codebook_beats_random_codebook():
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(loc=m, scale=0.2, size=(60, 2)) for m in ((0, 0), (4, 0), (0, 4), (4, 4))])
    book = train_codebook(X, 4, rng=0)
    rand = X[rng.choice(len(X), 4, replace=False)]
    assert vector_quantize(X, book).error.mean() <= vector_quantize(X, rand).error.mean() + 1e-12
    assert vector_quantize(X, book).error.mean() < 0.5
    with pytest.raises(ValueError):
        train_codebook(X[:3], 4)


def test_commitment_loss_and_gradient_by_finite_differences():
    rng = np.random.default_rng(2)
    z, c = rng.normal(size=(5, 3)), rng.normal(size=(8, 3))
    q = vector_quantize(z, c).quantized                                  # codewords: constants for the gradient
    assert commitment_loss(z, q) == pytest.approx(np.mean(np.sum((z - q) ** 2, axis=1)))
    g = vq_backward(np.zeros_like(z), z, q, commitment_weight=0.7)
    num = np.zeros_like(z)
    for i in np.ndindex(z.shape):
        d = np.zeros_like(z)
        d[i] = 1e-6
        num[i] = 0.7 * (commitment_loss(z + d, q) - commitment_loss(z - d, q)) / 2e-6
    assert np.allclose(g, num, atol=1e-6)


def test_straight_through_copies_the_gradient():
    z = np.random.default_rng(3).normal(size=(4, 2))
    q = z + 0.1
    grad_q = np.random.default_rng(4).normal(size=(4, 2))
    assert np.allclose(vq_backward(grad_q, z, q, commitment_weight=0.0), grad_q)


def test_ema_update_properties():
    rng = np.random.default_rng(5)
    c = rng.normal(size=(4, 2))
    count, total = init_ema_state(c)
    z = rng.normal(size=(30, 2))
    ids = nearest_codeword(z, c)
    new, n2, t2 = ema_update_codebook(c, count, total, z, ids, decay=0.9)
    unused = np.setdiff1d(np.arange(4), ids)
    assert np.allclose(new[unused], c[unused])                          # nobody chose it: it stays put
    new0, _, _ = ema_update_codebook(c, count, total, z, ids, decay=0.0)
    for k in np.unique(ids):
        assert np.allclose(new0[k], z[ids == k].mean(axis=0))           # decay 0: exactly the group mean
    assert np.array_equal(c, init_ema_state(c)[1])                      # inputs untouched
    cur, cnt, tot = c, count, total
    for _ in range(300):                                                # repeated updates reach the group means
        cur, cnt, tot = ema_update_codebook(cur, cnt, tot, z, nearest_codeword(z, cur), decay=0.9)
    again = nearest_codeword(z, cur)
    for k in np.unique(again):
        assert np.allclose(cur[k], z[again == k].mean(axis=0), atol=1e-6)
    with pytest.raises(ValueError):
        ema_update_codebook(c, count, total, z, ids, decay=1.0)


def test_residual_quantization_by_hand():
    z = np.array([2.6, 1.8])
    cb1 = np.array([[3, 1], [-1, 2], [0, -2], [1, 3]], dtype=float)
    cb2 = np.array([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])
    r = rvq_encode(z, [cb1, cb2])
    assert r.ids.tolist() == [[0, 0]]
    assert np.allclose(r.inputs[1], [-0.4, 0.8])                        # what is left over
    assert np.allclose(r.quantized, [2.5, 1.5])
    assert r.errors == pytest.approx([0.894427, 0.316228], abs=1e-6)   # the error falls from 0.89 to 0.32
    assert rvq_capacity([4, 4]) == (8, 16)                              # 8 stored vectors reach 16 points
    assert np.allclose(rvq_decode(r.ids, [cb1, cb2]), r.quantized)


def test_rvq_trained_stages_reduce_error_and_use_fewer_stages():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 4))
    books = train_rvq_codebooks(X, 3, 8, rng=0)
    r = rvq_encode(X, books)
    assert r.ids.shape == (400, 3) and np.all(np.diff(r.errors) < 0)
    two = rvq_encode(X, books, n_codebooks=2)
    assert two.ids.shape == (400, 2) and np.array_equal(two.ids, r.ids[:, :2])
    assert np.allclose(rvq_decode(r.ids[:, :2], books), two.quantized)    # decoding fewer stages is allowed
    assert rvq_commitment_loss(r) == pytest.approx(
        sum(np.mean(np.sum((r.inputs[q] - r.codewords[q]) ** 2, axis=1)) for q in range(3)))


def test_rvq_validation_and_empty_input():
    books = [np.eye(2), np.eye(2)]
    with pytest.raises(ValueError):
        rvq_encode(np.zeros((3, 5)), books)
    with pytest.raises(ValueError):
        rvq_encode(np.zeros((3, 2)), books, n_codebooks=3)
    with pytest.raises(ValueError):
        rvq_decode([[0, 5]], books)
    r = rvq_encode(np.zeros((0, 2)), books)
    assert r.ids.shape == (0, 2) and rvq_commitment_loss(r) == 0.0
    with pytest.raises(ValueError):
        rvq_capacity([])


def test_random_bandwidth_gives_whole_codebooks():
    rng = np.random.default_rng(7)
    seen = {sample_n_codebooks(rng, 75, 1024, [1500, 3000, 6000, 12000, 24000]) for _ in range(200)}
    assert seen == {2, 4, 8, 16, 32}
    with pytest.raises(ValueError):
        sample_n_codebooks(0, 75, 1024, [1000])

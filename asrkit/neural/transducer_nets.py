"""Prediction and joint networks of a transducer (forward pass, NumPy).

The prediction network reads the labels written so far and never sees the audio: it is a language
model inside the recognizer.  The joint network combines one encoder column with one prediction vector
and scores every label plus the blank.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .ops import log_softmax
from .rnn import init_lstm_params, lstm_step

__all__ = ["init_prediction_network", "prediction_network", "prediction_step", "init_joint_network",
           "joint_logits", "joint_log_probs", "joint_grid", "make_transducer_fns"]


def init_prediction_network(rng, vocab_size: int, embed_dim: int, hidden: int) -> dict:
    """Embedding table ``(V, E)`` and one LSTM layer."""
    rng = np.random.default_rng(rng)
    return {"embed": rng.normal(0, 0.5, (vocab_size, embed_dim)), "lstm": init_lstm_params(rng, embed_dim, hidden)}


def _zero_state(params):
    H = params["lstm"]["u"].shape[0]
    return np.zeros(H), np.zeros(H)


def prediction_step(params: dict, state, token: int):
    """Feed one label -> ``(vector (H,), new_state)``; ``state=None`` starts from zeros."""
    h, c = _zero_state(params) if state is None else state
    h, c = lstm_step(params["embed"][token], h, c, params["lstm"])
    return h, (h, c)


def prediction_network(params: dict, labels: Sequence[int], start_token: int = 0) -> np.ndarray:
    """Vectors for every prefix of ``labels``: ``(U + 1, H)``; row ``u`` has seen ``start_token, y_1..y_u``."""
    out, state = [], None
    for tok in [start_token, *labels]:
        v, state = prediction_step(params, state, int(tok))
        out.append(v)
    return np.stack(out)


def init_joint_network(rng, enc_dim: int, pred_dim: int, joint_dim: int, vocab_size: int) -> dict:
    """Projections of the encoder and prediction vectors and the output layer (``vocab_size`` includes blank)."""
    rng = np.random.default_rng(rng)
    return {"we": rng.normal(0, 1 / np.sqrt(enc_dim), (enc_dim, joint_dim)),
            "wp": rng.normal(0, 1 / np.sqrt(pred_dim), (pred_dim, joint_dim)), "b": np.zeros(joint_dim),
            "wo": rng.normal(0, 1 / np.sqrt(joint_dim), (joint_dim, vocab_size)), "bo": np.zeros(vocab_size)}


def joint_logits(params: dict, enc, pred) -> np.ndarray:
    """``W_o tanh(W_e enc + W_p pred + b) + b_o``; ``enc`` and ``pred`` broadcast against each other."""
    z = np.tanh(np.asarray(enc, dtype=float) @ params["we"] + np.asarray(pred, dtype=float) @ params["wp"] + params["b"])
    return z @ params["wo"] + params["bo"]


def joint_log_probs(params: dict, enc, pred) -> np.ndarray:
    """Log-softmax of :func:`joint_logits`."""
    return log_softmax(joint_logits(params, enc, pred), axis=-1)


def joint_grid(params: dict, enc, pred) -> np.ndarray:
    """All ``(t, u)`` pairs at once: ``enc`` ``(T, De)``, ``pred`` ``(U + 1, P)`` -> log-probs ``(T, U + 1, V)``."""
    enc, pred = np.asarray(enc, dtype=float), np.asarray(pred, dtype=float)
    return joint_log_probs(params, enc[:, None, :], pred[None, :, :])


def make_transducer_fns(pred_params: dict, joint_params: dict) -> tuple:
    """Callables for the transducer decoders: ``(predict_fn, joint_fn)``.

    ``predict_fn(state, token) -> (vector, state)`` and ``joint_fn(enc_t, vector) -> log_probs (V,)``.
    """
    def predict_fn(state, token):
        return prediction_step(pred_params, state, token)

    def joint_fn(enc_t, vec):
        return joint_log_probs(joint_params, enc_t, vec)

    return predict_fn, joint_fn

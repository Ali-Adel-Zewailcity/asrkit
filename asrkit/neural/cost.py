"""What each way of seeing context costs: receptive field, operations, parallelism, live audio."""
from __future__ import annotations

__all__ = ["layer_cost", "context_table"]


def layer_cost(kind: str, n_frames: int, d_model: int, kernel: int = 31) -> int:
    """Dominant multiply-add count of one layer on ``n_frames`` frames of width ``d_model``.

    * ``"cnn"``: ``T k d^2`` (full convolution) - linear in ``T``;
    * ``"depthwise_cnn"``: ``T k d`` - linear in ``T``;
    * ``"bilstm"``: two directions x 4 gates x (input + recurrent) matrices: ``16 T d^2`` - linear in ``T``;
    * ``"attention"``: projections ``4 T d^2`` plus scores and mixing ``2 T^2 d`` - quadratic in ``T``.
    """
    T, d = n_frames, d_model
    if kind == "cnn":
        return T * kernel * d * d
    if kind == "depthwise_cnn":
        return T * kernel * d
    if kind == "bilstm":
        return 16 * T * d * d
    if kind == "attention":
        return 4 * T * d * d + 2 * T * T * d
    raise ValueError("kind must be 'cnn', 'depthwise_cnn', 'bilstm' or 'attention'")


def context_table() -> dict:
    """Comparison of the three families: how far it sees, cost in ``T``, parallel over frames, live audio."""
    return {
        "cnn": {"sees": "a fixed window, wider with depth", "cost": "linear", "parallel": True, "live": True},
        "bilstm": {"sees": "the whole utterance", "cost": "linear", "parallel": False, "live": False},
        "attention": {"sees": "the whole utterance", "cost": "quadratic", "parallel": True,
                      "live": "only with a mask"},
    }

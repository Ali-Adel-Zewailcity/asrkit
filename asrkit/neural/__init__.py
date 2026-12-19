"""Forward-pass building blocks of neural encoders and decoders, in plain NumPy.

Reference implementations for inspection, testing and small-scale experiments: convolutions, masks,
self-attention (absolute and relative positions), LSTMs, subsampling arithmetic, a Conformer block, the
prediction/joint networks of a transducer and the convolutional encoder/decoder of a neural audio codec.
There is no training here: weights are plain arrays that you can fill from any framework.
"""
from .ops import sigmoid, softmax, log_softmax, relu, elu, swish, glu, layer_norm, batch_norm_infer, linear
from .conv import (conv_output_length, conv1d, conv_transpose1d, depthwise_conv1d, receptive_field,
                   receptive_field_seconds, kernel_span_s)
from .masks import padding_mask, causal_mask, chunk_mask, window_mask, algorithmic_latency_s
from .attention import (scaled_dot_product_attention, multi_head_attention, sinusoidal_positions,
                        relative_positional_encoding, rel_shift, rel_multi_head_attention, init_attention_params)
from .rnn import init_lstm_params, lstm_forward, bilstm_forward
from .subsampling import (subsampled_length, frame_rate_hz, frames_in_window, CTCBudget, ctc_budget,
                          max_ctc_subsampling, frame_stack_subsample, init_conv_subsampling, conv_subsample)
from .cost import layer_cost, context_table
from .conformer import (ConformerConfig, init_conformer_block, conformer_block, init_conformer_encoder,
                        conformer_encoder, count_parameters)
from .codec_nets import (CodecNetConfig, codec_downsampling, init_codec_encoder, codec_encoder, init_codec_decoder,
                         codec_decoder)
from .transducer_nets import (init_prediction_network, prediction_network, prediction_step,
                              init_joint_network, joint_logits, joint_log_probs, joint_grid, make_transducer_fns)

__all__ = [
    "sigmoid", "softmax", "log_softmax", "relu", "elu", "swish", "glu", "layer_norm", "batch_norm_infer", "linear",
    "conv_output_length", "conv1d", "conv_transpose1d", "depthwise_conv1d", "receptive_field",
    "receptive_field_seconds", "kernel_span_s",
    "padding_mask", "causal_mask", "chunk_mask", "window_mask", "algorithmic_latency_s",
    "scaled_dot_product_attention", "multi_head_attention", "sinusoidal_positions",
    "relative_positional_encoding", "rel_shift", "rel_multi_head_attention", "init_attention_params",
    "init_lstm_params", "lstm_forward", "bilstm_forward",
    "subsampled_length", "frame_rate_hz", "frames_in_window", "CTCBudget", "ctc_budget",
    "max_ctc_subsampling", "frame_stack_subsample", "init_conv_subsampling", "conv_subsample",
    "layer_cost", "context_table",
    "ConformerConfig", "init_conformer_block", "conformer_block", "init_conformer_encoder",
    "conformer_encoder", "count_parameters",
    "CodecNetConfig", "codec_downsampling", "init_codec_encoder", "codec_encoder", "init_codec_decoder",
    "codec_decoder",
    "init_prediction_network", "prediction_network", "prediction_step", "init_joint_network",
    "joint_logits", "joint_log_probs", "joint_grid", "make_transducer_fns",
]

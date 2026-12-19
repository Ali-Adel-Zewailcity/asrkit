"""Neural-codec building blocks: bit-rate arithmetic, vector and residual quantisation, codec losses, a codec
model and prompted generation with a codec language model."""
from .bitrate import (raw_bit_rate, bits_per_code, codec_frame_rate, codec_bit_rate, compression_ratio,
                      n_codebooks_for_bit_rate, bit_rate_table)
from .vq import (VQResult, nearest_codeword, vq_encode, vq_decode, vector_quantize, train_codebook,
                 commitment_loss, vq_backward, init_ema_state, ema_update_codebook)
from .rvq import (RVQResult, rvq_encode, rvq_decode, rvq_commitment_loss, train_rvq_codebooks, rvq_capacity,
                  sample_n_codebooks)

from .lm import (select_prompt, ar_training_pair, NARExample, nar_training_example, sum_codebook_embeddings,
                 codec_ar_generate, codec_nar_generate, codec_zero_shot_generate)
from .model import CodecConfig, NeuralCodec
from .losses import (time_domain_loss, mel_spectrogram, multiscale_spectral_loss, adversarial_generator_loss,
                     discriminator_loss, feature_matching_loss, combine_losses)

__all__ = [
    "raw_bit_rate", "bits_per_code", "codec_frame_rate", "codec_bit_rate", "compression_ratio",
    "n_codebooks_for_bit_rate", "bit_rate_table",
    "VQResult", "nearest_codeword", "vq_encode", "vq_decode", "vector_quantize", "train_codebook",
    "commitment_loss", "vq_backward", "init_ema_state", "ema_update_codebook",
    "RVQResult", "rvq_encode", "rvq_decode", "rvq_commitment_loss", "train_rvq_codebooks", "rvq_capacity",
    "sample_n_codebooks",
    "select_prompt", "ar_training_pair", "NARExample", "nar_training_example", "sum_codebook_embeddings",
    "codec_ar_generate", "codec_nar_generate", "codec_zero_shot_generate",
    "CodecConfig", "NeuralCodec",
    "time_domain_loss", "mel_spectrogram", "multiscale_spectral_loss", "adversarial_generator_loss",
    "discriminator_loss", "feature_matching_loss", "combine_losses",
]

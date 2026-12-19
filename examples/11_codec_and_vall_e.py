"""Lecture 11: bits, vector and residual quantisation, codec losses, and prompted codec generation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.codec import (CodecConfig, NeuralCodec, bit_rate_table, codec_frame_rate, codec_zero_shot_generate,
                          compression_ratio, multiscale_spectral_loss, raw_bit_rate, rvq_capacity, rvq_encode,
                          time_domain_loss, train_rvq_codebooks)
from asrkit.neural import CodecNetConfig

fr = codec_frame_rate(24000, (2, 4, 5, 8))
print("frame rate:", fr, "vectors/s | raw:", raw_bit_rate(24000), "bit/s | 8 codebooks:", bit_rate_table(fr, 1024, [8]),
      "| compression x%.0f" % compression_ratio(raw_bit_rate(24000), 6000))
print("bit rate per number of codebooks:", bit_rate_table(fr, 1024, [2, 4, 8, 16, 32]))

# one vector through two codebooks (4 entries each): the error falls and 8 stored vectors reach 16 points
z = np.array([2.6, 1.8])
cb1 = np.array([[3, 1], [-1, 2], [0, -2], [1, 3]], float)
cb2 = np.array([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])
r = rvq_encode(z, [cb1, cb2])
print("\ncodes", r.ids.tolist(), "rebuilt", r.quantized[0], "error per stage", r.errors.round(2), "capacity", rvq_capacity([4, 4]))

# k-means codebooks: more stages, less error
X = np.random.default_rng(0).normal(size=(500, 4))
books = train_rvq_codebooks(X, 4, 16, rng=0)
print("mean error after each of 4 stages:", rvq_encode(X, books).errors.round(3))

# a tiny random codec: sound -> integers -> sound
cfg = CodecConfig(net=CodecNetConfig(channels=4, dim=8), codebook_size=16, n_codebooks=4)
codec = NeuralCodec(cfg, rng=0)
x = np.random.default_rng(1).normal(scale=0.1, size=24000)
codes = codec.encode(x)
y = codec.decode(codes, n_samples=len(x))
print("\ncodes", codes.shape, "= (frames, codebooks) | bit rate", codec.bit_rate(), "bit/s | rebuilt", y.shape)
print("losses (random weights, so large): time %.3f  spectral %.3f" % (time_domain_loss(x, y), multiscale_spectral_loss(x, y, 24000)))

# say new text in a prompt's voice: the two models are plain functions here (toy stand-ins)
K = 16
def lp_one(k, n):
    v = np.full(n, -np.inf); v[k] = 0.0; return v
ar = lambda phon, so_far: lp_one(K if len(so_far) >= len(codes) + 5 else (so_far[-1] + 1) % K, K + 1)
nar = lambda stage, phon, prompt, prev: np.stack([lp_one((int(f) + stage) % K, K) for f in prev[:, 0]])
new = codec_zero_shot_generate(ar, nar, phonemes=[3, 4, 5], prompt_phonemes=[1, 2], prompt_codes=codes, eos=K, rng=0)
print("\nzero-shot generation: new codes", new.shape, "->", codec.decode(new).shape, "samples")

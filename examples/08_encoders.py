"""Lecture 8: subsampling vs the CTC constraint, context cost, masks, and a Conformer block with ablations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.neural import (ConformerConfig, algorithmic_latency_s, chunk_mask, conformer_encoder, count_parameters,
                           ctc_budget, init_conformer_encoder, kernel_span_s, layer_cost, receptive_field)

print("Activity 1 - will the loss fit? (10 s = 1000 frames)")
for name, U, R in (("Arabic characters", 120, 8), ("English", 40, 3)):
    for f in (4, 8):
        b = ctc_budget(1000, f, U, R)
        print(f"  {name:18s} {f}x: T = {b.frames:4d}, U + R = {b.needed:3d} -> {'ok' if b.ok else 'NO ALIGNMENT, loss = inf'}")
print("  subword tokens (2 per word-ish, U = 35) at 8x:", ctc_budget(1000, 8, 35, 0))

print("\nCost in T (d = 256):")
for kind in ("cnn", "bilstm", "attention"):
    c1, c2 = layer_cost(kind, 1000, 256), layer_cost(kind, 2000, 256)
    print(f"  {kind:10s} doubling T multiplies the cost by {c2 / c1:.2f}")
print("depthwise kernel 32 at 40 ms covers", kernel_span_s(32, 0.04), "s; two 3x3 stride-2 convs see", receptive_field([(3, 2), (3, 2)]))

print("\nchunked attention, chunk 2, one chunk of history (row = query frame):")
print(chunk_mask(6, 2, 1).astype(int))
print("latency of 8-frame chunks at 40 ms: worst", algorithmic_latency_s(8, 0.04), "s, mean", algorithmic_latency_s(8, 0.04, kind="mean"), "s")

print("\nConformer ablations (random weights; parameter counts only):")
base = ConformerConfig(d_model=64, n_heads=4, d_ff=256, kernel_size=15)
x = np.random.default_rng(0).normal(size=(200, 80))
for label, cfg in (("full", base), ("no conv module", base.with_(use_conv=False)), ("one FF", base.with_(macaron=False)),
                   ("ReLU", base.with_(activation="relu")), ("absolute positions", base.with_(relative_positions=False))):
    p = init_conformer_encoder(0, cfg, 4, 80)
    print(f"  {label:20s} params = {count_parameters(p):7d}  output {conformer_encoder(x, p, cfg).shape}")

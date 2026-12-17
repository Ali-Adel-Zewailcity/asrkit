"""Assignment 2, step 4: degrade -> re-run ASR -> WER. Uses a stand-in ASR; plug the real one in."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.dsp import sine_wave, additive_synthesis
from asrkit.experiments import degradation_sweep

fs = 16000
x = 0.3 * additive_synthesis([500, 1500, 3500], [1, 1, 1], 1.0, fs)

def fake_asr(y, f):
    """Stand-in: 'hears' one word per spectral peak that survives. Replace with your Assignment-1 system."""
    spec = np.abs(np.fft.rfft(y)); freqs = np.fft.rfftfreq(len(y), 1 / f)
    return " ".join(w for w, hz in zip("low mid high".split(), (500, 1500, 3500))
                    if spec[np.argmin(abs(freqs - hz))] > 0.2 * spec.max())

for r in degradation_sweep(x, fs, "low mid high", fake_asr):
    print(f"{r.kind:14s} {r.setting:6d}  WER={r.wer:.2f}  hyp={r.hypothesis!r}")

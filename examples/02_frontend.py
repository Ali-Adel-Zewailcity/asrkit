"""Lecture 3: the whole spectral front end, waveform -> log-mel -> MFCC."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.dsp import synth_vowel
from asrkit.features import FrontEnd, bin_spacing, hz_to_mel, leakage_ratio
from asrkit.dsp import hann
from asrkit.dsp.windows import rectangular

fs = 16000
x = synth_vowel(120, [700, 1200, 2600], 2.0, fs)
fe = FrontEnd()
print("samples", len(x), "-> frames", fe.num_frames(len(x)))
print("STFT          ", fe.stft(x).shape)
print("power spec    ", fe.power_spectrogram(x).shape)
print("log-mel       ", fe.log_mel(x).shape)
print("MFCC + deltas ", fe.mfcc(x).shape)
print("bin spacing (Hz):", bin_spacing(512, fs), "| mel(1000), mel(8000):", round(float(hz_to_mel(1000))), round(float(hz_to_mel(8000))))
n = np.arange(512)
print("leakage 3 cycles  :", f"{leakage_ratio(np.sin(2*np.pi*3*n/512)):.2e}")
print("leakage 3.5 cycles:", f"{leakage_ratio(np.sin(2*np.pi*3.5*n/512)):.2e}", "(rectangular)",
      f"{leakage_ratio(np.sin(2*np.pi*3.5*n/512), hann(512)):.2e}", "(hann)")

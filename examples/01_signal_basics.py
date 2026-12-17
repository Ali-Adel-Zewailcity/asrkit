"""Lecture 2: waveform, sampling/aliasing, quantisation, framing, F0, voicing, formants."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.dsp import *

fs = 16000
print("period of 440 Hz tone (ms):", float(period_from_frequency(440)) * 1000)
print("fs=11 Hz, 9 Hz wave aliases to", float(alias_frequency(9, 11)), "Hz")
print("16-bit levels:", n_levels(16), "| SNR 4/8/16 bit:",
      [round(quantization_snr_db(np.sin(np.linspace(0, 50, 5000)), b), 1) for b in (4, 8, 16)])
print("frames in 2 s @16 kHz:", num_frames(32000, samples_from_ms(25, fs), samples_from_ms(10, fs)))

# "cat"-like utterance: noise burst + vowel + silence
x = concat_segments(fricative_noise(0.15, fs), synth_vowel(130, [700, 1200, 2600], 0.4, fs, f0_end=100),
                    silence(0.1, fs), fricative_noise(0.05, fs))
track = pitch_contour(x, fs)
print("voiced regions (frames):", mask_to_segments(track.voiced))
print("median F0 (Hz):", round(float(np.nanmedian(track.f0)), 1))
vowel_frame = x[int(0.3 * fs):int(0.3 * fs) + 400]
print("formants F1,F2,F3 (Hz):", estimate_formants(vowel_frame, fs).round(0))

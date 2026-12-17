"""Library-wide defaults (override per call or through ``FrontEndConfig``).

* 16 kHz: the usual sampling rate for ASR models (wideband speech).
* 25 ms frames with a 10 ms hop.
* 512-point FFT (a 400-sample frame is zero-padded to the next power of two).
* 80 mel channels for neural models; 13 MFCCs (39 with deltas) for classical models.
"""

DEFAULT_SAMPLE_RATE = 16_000
FRAME_MS = 25.0
HOP_MS = 10.0
N_FFT = 512
N_MELS = 80
N_MFCC = 13
LOG_EPS = 1e-10          # the epsilon in log(E + eps) that avoids log 0

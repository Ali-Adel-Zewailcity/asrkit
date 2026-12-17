"""Reading and writing WAV files as float arrays in [-1, 1]."""
from __future__ import annotations

import numpy as np
from scipy.io import wavfile

from ..dsp.sampling import resample


def load_wav(path, target_fs: int | None = None, mono: bool = True):
    """Load a WAV file -> ``(samples float64 in [-1,1], sample_rate)``.

    ``target_fs`` resamples (e.g. 44.1/48 kHz recordings -> 16 kHz for ASR).
    """
    fs, data = wavfile.read(path)
    if data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):
        x = data.astype(np.float64) / float(np.iinfo(data.dtype).max + 1)
    else:
        x = data.astype(np.float64)
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    if target_fs is not None and target_fs != fs:
        x = resample(x, fs, target_fs)
        fs = target_fs
    return x, int(fs)


def save_wav(path, x, fs: int, bits: int = 16):
    """Save float samples in [-1, 1] as a PCM WAV file (16- or 32-bit)."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    if bits == 16:
        data = np.round(x * 32767).astype(np.int16)
    elif bits == 32:
        data = np.round(x * 2147483647).astype(np.int32)
    else:
        raise ValueError("bits must be 16 or 32")
    wavfile.write(path, int(fs), data)

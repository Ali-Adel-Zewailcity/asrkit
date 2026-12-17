"""Reading and writing audio.

WAV (8/16/32-bit PCM and float) works out of the box. FLAC, OGG/Vorbis and other formats supported by
libsndfile need the optional ``soundfile`` package (``pip install soundfile``); it is used automatically
when installed.

Conventions: samples are floats in ``[-1, 1]``; mono audio has shape ``(n_samples,)`` and multi-channel
audio ``(n_samples, n_channels)``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from scipy.io import wavfile

from ..dsp.sampling import resample

PathOrFile = Union[str, "os.PathLike[str]", BinaryIO]


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    n_samples: int          # per channel
    n_channels: int

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.n_samples / self.sample_rate


def _soundfile():
    try:
        import soundfile
        return soundfile
    except ImportError:
        return None


def _is_wav(source) -> bool:
    if isinstance(source, (str, os.PathLike)):
        return Path(source).suffix.lower() in (".wav", ".wave")
    return True          # file-like objects: assume WAV when soundfile is unavailable


def _int_to_float(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.uint8:
        return (data.astype(np.float64) - 128.0) / 128.0
    if np.issubdtype(data.dtype, np.integer):
        return data.astype(np.float64) / float(np.iinfo(data.dtype).max + 1)
    return data.astype(np.float64)


def get_audio_info(source: PathOrFile) -> AudioInfo:
    """Sample rate, length and channel count without decoding the whole file when possible."""
    sf = _soundfile()
    if sf is not None:
        info = sf.info(source)
        return AudioInfo(int(info.samplerate), int(info.frames), int(info.channels))
    if not _is_wav(source):
        raise RuntimeError("reading non-WAV audio requires the 'soundfile' package: pip install soundfile")
    fs, data = wavfile.read(source)
    return AudioInfo(int(fs), data.shape[0], 1 if data.ndim == 1 else data.shape[1])


def load_audio(source: PathOrFile, target_fs: int | None = None, mono: bool = True,
               offset: float = 0.0, duration: float | None = None, dtype=np.float32):
    """Load audio -> ``(samples, sample_rate)``.

    Parameters
    ----------
    source : path or binary file object.
    target_fs : resample to this rate (e.g. 16000); ``None`` keeps the original.
    mono : average channels down to one.
    offset, duration : read only ``[offset, offset + duration)`` seconds.
    dtype : output dtype (default float32).
    """
    sf = _soundfile()
    if sf is not None:
        with sf.SoundFile(source) as f:
            fs = int(f.samplerate)
            start = int(round(offset * fs))
            f.seek(min(start, f.frames))
            frames = -1 if duration is None else int(round(duration * fs))
            data = f.read(frames, dtype="float64", always_2d=False)
    else:
        if not _is_wav(source):
            raise RuntimeError("reading non-WAV audio requires the 'soundfile' package: pip install soundfile")
        fs, raw = wavfile.read(source)
        fs = int(fs)
        data = _int_to_float(raw)
        start = int(round(offset * fs))
        end = None if duration is None else start + int(round(duration * fs))
        data = data[start:end]
    if mono and data.ndim == 2:
        data = data.mean(axis=1)
    if target_fs is not None and int(target_fs) != fs:
        data = resample(data, fs, int(target_fs), axis=0)
        fs = int(target_fs)
    return data.astype(dtype, copy=False), fs


def save_audio(path, x, fs: int, bits: int = 16, format: str | None = None) -> None:
    """Write float samples in ``[-1, 1]`` (clipped). The container is taken from the file extension.

    Without ``soundfile`` only 16/32-bit PCM WAV is available.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    sf = _soundfile()
    if sf is not None:
        if bits not in (16, 24, 32):
            raise ValueError("bits must be 16, 24 or 32")
        fmt = (format or Path(path).suffix.lstrip(".")).upper()
        fmt = {"WAVE": "WAV", "OGA": "OGG"}.get(fmt, fmt)
        subtype = {16: "PCM_16", 24: "PCM_24", 32: "PCM_32"}[bits]
        if not sf.check_format(fmt, subtype):
            subtype = None                      # container default (e.g. Vorbis for OGG)
        sf.write(str(path), x, int(fs), subtype=subtype, format=format)
        return
    if not _is_wav(path) and format not in (None, "WAV"):
        raise RuntimeError("writing non-WAV audio requires the 'soundfile' package")
    if bits == 16:
        data = np.round(x * 32767).astype(np.int16)
    elif bits == 32:
        data = np.round(x * 2147483647).astype(np.int32)
    else:
        raise ValueError("without soundfile, bits must be 16 or 32")
    wavfile.write(path, int(fs), data)

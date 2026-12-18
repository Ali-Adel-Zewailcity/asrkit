"""Long audio with a fixed-length decoder window.

A model that only accepts a fixed window (padded or cut to exactly ``window_s``) is run window by
window.  Cutting at fixed positions can lose or repeat a word that falls on a boundary.  Moving the next
window to the end of the last finished segment (``strategy="seek"``) avoids that, at the cost of timing
errors accumulating from window to window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["Segment", "transcribe_long"]


@dataclass
class Segment:
    start: float          # seconds from the start of the audio
    end: float
    text: str


def transcribe_long(x, fs: float, transcribe_window: Callable, window_s: float = 30.0, strategy: str = "seek"):
    """Transcribe audio of any length -> ``(segments, window_starts_s)``.

    ``transcribe_window(chunk, offset_s)`` receives exactly ``window_s`` of audio (zero-padded at the end)
    and returns ``[(start, end, text), ...]`` with times relative to the window.

    * ``strategy="fixed"``: windows start every ``window_s`` seconds.
    * ``strategy="seek"``: the next window starts where the last returned segment ended (if it ended
      before the window did); it falls back to a full step when no segment is returned.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be a 1-D waveform")
    if strategy not in ("fixed", "seek"):
        raise ValueError("strategy must be 'fixed' or 'seek'")
    if window_s <= 0 or fs <= 0:
        raise ValueError("window_s and fs must be > 0")
    W = int(round(window_s * fs))
    segments: list = []
    starts: list = []
    seek = 0
    while seek < len(x):
        chunk = x[seek:seek + W]
        if len(chunk) < W:
            chunk = np.pad(chunk, (0, W - len(chunk)))
        offset = seek / fs
        starts.append(offset)
        segs = list(transcribe_window(chunk, offset))
        for s, e, text in segs:
            segments.append(Segment(offset + s, offset + e, text))
        step = W
        if strategy == "seek" and segs:
            last_end = max(e for _, e, _ in segs)
            if 0 < last_end < window_s:
                step = max(int(round(last_end * fs)), 1)
        seek += step
    return segments, starts

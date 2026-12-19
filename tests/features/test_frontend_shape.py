import numpy as np

from asrkit.features import FrontEnd


def test_two_second_clip_gives_198_frames_of_39_mfcc():
    x = np.random.default_rng(0).normal(scale=0.1, size=32000)       # 2 s at 16 kHz
    assert FrontEnd().mfcc(x).shape == (198, 39)

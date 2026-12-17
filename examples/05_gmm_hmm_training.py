"""Lecture 6: GMM-HMM training and isolated-word recognition on synthetic 2-D features."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.acoustic import GMMHMM, IsolatedWordRecognizer

rng = np.random.default_rng(0)
def utt(centres):
    return np.concatenate([np.array(c) + 0.4 * rng.standard_normal((rng.integers(6, 12), 2)) for c in centres])

words = {"salaam": [[0, 0], [4, 1], [8, 4]], "cat": [[0, 5], [5, 5], [9, 0]]}
models = {}
for w, c in words.items():
    m = GMMHMM(3, n_mix=2)
    hist = m.fit([utt(c) for _ in range(12)], method="viterbi", n_iter=15)
    print(f"{w}: trained in {len(hist)} Viterbi rounds, final frames moved = {hist[-1]['n_changed']}")
    models[w] = m

rec = IsolatedWordRecognizer(models)
for w, c in words.items():
    test = utt(c)
    print(f"true={w:7s} forward->{rec.recognize(test)[0]:7s} viterbi->{rec.recognize(test, 'viterbi')[0]}")
print("forced alignment of a 'salaam' utterance:", models["salaam"].align(utt(words["salaam"])))

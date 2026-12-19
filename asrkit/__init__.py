"""asrkit - building blocks for automatic speech recognition.

Sub-packages
------------
audio       reading/writing audio, resampling, VAD, chunking, augmentation
dsp         signal primitives: sampling, windows, framing, pitch, formants, synthesis
features    DFT/STFT, mel filterbank, log-mel, MFCC, SpecAugment, normalisation, ``FrontEnd``
text        text normalisation, vocabularies and tokenizers
data        manifests, datasets, padding and batching
hmm         HMM forward/backward, Viterbi, Baum-Welch, forced alignment
gmm         Gaussian mixtures, k-means, EM
acoustic    GMM-HMM word/phone models and an isolated-word recogniser
sequence    CTC and transducer lattices, losses, gradients, alignments
neural      forward-pass encoder blocks: conv, attention, LSTM, Conformer, transducer and codec networks
decoding    CTC (greedy, beam, language-model fusion), transducer, attention, sampling and long-form decoding
codec       neural-codec building blocks: bit rates, vector / residual quantisation, losses, codec language-model generation
evaluation  WER / CER and error analysis
experiments robustness sweeps (sample-rate / bit-depth degradation)
"""
from . import (acoustic, audio, codec, config, data, decoding, dsp, evaluation, experiments, features, gmm, hmm,
               linguistics, neural, sequence, text, utils)
from .features import FrontEnd, FrontEndConfig
from .hmm import HMM, DiscreteHMM, forward, viterbi, forward_backward
from .gmm import DiagonalGMM
from .acoustic import GMMHMM, IsolatedWordRecognizer
from .evaluation import wer

__version__ = "0.3.0"

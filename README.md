# asrkit

Building blocks for automatic speech recognition in pure NumPy/SciPy: audio loading and preprocessing,
feature extraction, data handling, classical HMM/GMM acoustic models, CTC decoding and evaluation.
Each piece is a small, reusable function or class, so it can serve both as a learning tool and as
infrastructure for larger ASR systems.

## Installation

```bash
pip install asrkit                 # numpy + scipy only (WAV support included)
pip install "asrkit[audio]"        # + soundfile: FLAC, OGG and other formats
pip install "asrkit[all]"          # + matplotlib for plotting helpers
```

## Quick tour

```python
from asrkit.audio import load_audio, trim_silence
from asrkit.features import FrontEnd, spec_augment

x, fs = load_audio("speech.wav", target_fs=16000)         # float32 mono, resampled
x, _ = trim_silence(x, fs)

fe = FrontEnd()                                            # 25 ms / 10 ms / 512-pt FFT / 80 mels
logmel = fe.log_mel(x)                                     # (T, 80)  neural-network input
mfcc = fe.mfcc(x)                                          # (T, 39)  MFCC + delta + delta-delta
train_feats = spec_augment(logmel)                         # time/frequency masking
```

Text, data and batching:

```python
from asrkit.text import normalize_text, CharTokenizer
from asrkit.data import read_manifest, SpeechDataset, batch_iterator

utts = read_manifest("train.jsonl")                        # {"audio_filepath": ..., "text": ..., "duration": ...}
tok = CharTokenizer.build(normalize_text(u.text) for u in utts)    # <blank> is id 0 (CTC convention)
ds = SpeechDataset(utts, FrontEnd().extractor("log_mel"), tokenizer=tok, text_fn=normalize_text)
for batch in batch_iterator(ds, batch_size=16, shuffle=True, bucket_by_duration=True):
    batch.features, batch.feature_lengths, batch.targets, batch.target_lengths   # padded NumPy arrays
```

Decoding and scoring:

```python
from asrkit.decoding import ctc_greedy_decode, ctc_prefix_beam_search
from asrkit.evaluation import corpus_wer, format_alignment, wer_counts

ids = ctc_greedy_decode(log_probs, blank=tok.blank_id)     # log_probs: (T, vocab)
hyp = tok.decode(ids)
print(corpus_wer(references, hypotheses).rate)
print(format_alignment(wer_counts(reference, hyp)))
```

Classical models:

```python
from asrkit.acoustic import GMMHMM, IsolatedWordRecognizer

model = GMMHMM(n_states=9, n_mix=4)                         # left-to-right, one GMM per state
model.fit([fe.mfcc(u) for u in word_utterances], method="viterbi")   # or "baum_welch"
model.score(fe.mfcc(x))                                    # log P(X | model), summed over alignments
model.align(fe.mfcc(x))                                    # best state per frame (forced alignment)
```

## Learn more

* **Tutorial:** [`Learn/asrkit_tutorial.ipynb`](Learn/asrkit_tutorial.ipynb) walks through the whole package with
  synthetic audio (no downloads needed).
* **Contributing:** see [`CONTRIBUTING.md`](CONTRIBUTING.md) (humans and AI tools) and [`AGENTS.md`](AGENTS.md) (rules).

## Package layout

| Sub-package | Contents |
|---|---|
| `asrkit.audio` | `load_audio` / `save_audio` (WAV; FLAC, OGG with `soundfile`), `get_audio_info`, mono/gain/normalisation, resampling, energy VAD, `trim_silence`, `chunk_audio`, noise / reverb / speed / shift augmentation |
| `asrkit.dsp` | sampling and quantisation, aliasing, windows, framing, RMS / dB, F0 tracking, voicing, LPC formants, source-filter synthesis |
| `asrkit.features` | DFT/FFT, STFT, mel filterbank, log-mel, MFCC and deltas, `FrontEnd`, mean/variance and sliding-window CMVN, frame splicing/stacking, SpecAugment |
| `asrkit.text` | text normalisation (incl. diacritic and Arabic-letter handling), `CharTokenizer`, `WordTokenizer`, save/load |
| `asrkit.data` | `Utterance` manifests (JSON-lines, Kaldi directories), `SpeechDataset`, padding, bucketed batching |
| `asrkit.hmm` | `HMM`, `forward`, `backward`, `forward_backward`, `viterbi`, Baum–Welch (`DiscreteHMM`), forced alignment, exhaustive reference implementations |
| `asrkit.gmm` | Gaussian densities, k-means, diagonal-covariance `DiagonalGMM` with EM |
| `asrkit.acoustic` | `GMMHMM` (Viterbi and Baum–Welch training), `IsolatedWordRecognizer`, `FrameScorer` protocol |
| `asrkit.decoding` | CTC greedy decoding, prefix beam search, CTC sequence probability |
| `asrkit.evaluation` | WER / CER, corpus WER, error counts and alignment display, real-time factor |
| `asrkit.experiments` | sample-rate / bit-depth degradation sweeps |
| `asrkit.linguistics` | phones, syllables, pronunciation `Lexicon` |

### Design notes

* **One emission interface.** All HMM algorithms take `log_pi`, `log_A` and a `log_obs` matrix of shape
  `(T, N)` holding `log b_j(x_t)`. They do not care whether it comes from a lookup table, a Gaussian
  mixture or a neural network, so new acoustic models plug into the same `forward`, `viterbi`
  and `forced_align`.
* **Log-domain arithmetic** throughout, so long utterances do not underflow.
* **Framework-agnostic.** Everything is plain NumPy; feature matrices are `(T, D)` arrays and batches
  are padded arrays plus length vectors, ready to hand to any deep-learning framework.

## License

TBD.

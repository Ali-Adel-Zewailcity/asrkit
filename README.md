# asrkit

Building blocks for automatic speech recognition in pure NumPy/SciPy: audio loading and preprocessing,
feature extraction, data handling, classical HMM/GMM and hybrid acoustic models, CTC and transducer objectives, forward-pass encoder blocks, decoding, evaluation, and neural-codec building blocks (quantisation, bit rates, codec language-model generation).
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

**Text, data and batching:**

```python
from asrkit.text import normalize_text, CharTokenizer
from asrkit.data import read_manifest, SpeechDataset, batch_iterator

utts = read_manifest("train.jsonl")                        # {"audio_filepath": ..., "text": ..., "duration": ...}
tok = CharTokenizer.build(normalize_text(u.text) for u in utts)    # <blank> is id 0 (CTC convention)
ds = SpeechDataset(utts, FrontEnd().extractor("log_mel"), tokenizer=tok, text_fn=normalize_text)
for batch in batch_iterator(ds, batch_size=16, shuffle=True, bucket_by_duration=True):
    batch.features, batch.feature_lengths, batch.targets, batch.target_lengths   # padded NumPy arrays
```

**Decoding and scoring:**

```python
from asrkit.decoding import ctc_greedy_decode, ctc_prefix_beam_search
from asrkit.evaluation import corpus_wer, format_alignment, wer_counts

ids = ctc_greedy_decode(log_probs, blank=tok.blank_id)     # log_probs: (T, vocab)
hyp = tok.decode(ids)
print(corpus_wer(references, hypotheses).rate)
print(format_alignment(wer_counts(reference, hyp)))
```

**Classical models:**

```python
from asrkit.acoustic import GMMHMM, IsolatedWordRecognizer

model = GMMHMM(n_states=9, n_mix=4)                         # left-to-right, one GMM per state
model.fit([fe.mfcc(u) for u in word_utterances], method="viterbi")   # or "baum_welch"
model.score(fe.mfcc(x))                                    # log P(X | model), summed over alignments
model.align(fe.mfcc(x))                                    # best state per frame (forced alignment)
```

**CTC, transducer and neural building blocks:**

```python
from asrkit.sequence import ctc_loss_and_grad, ctc_align, ctc_is_feasible, transducer_loss
from asrkit.decoding import ctc_prefix_beam_search_lm, transducer_beam_search, transcribe_long
from asrkit.neural import ConformerConfig, init_conformer_encoder, conformer_encoder, ctc_budget
from asrkit.text import NgramLM, build_task_prefix

loss, grad = ctc_loss_and_grad(logits, label_ids)          # (T, V) logits -> loss and d loss / d logits
ctc_budget(n_frames=1000, factor=8, n_labels=120, n_repeats=8)   # does CTC still fit after 8x subsampling?
lm = NgramLM(vocab_size=len(tok)).fit(train_label_sequences)
hyps = ctc_prefix_beam_search_lm(log_probs, lm, lm_weight=0.5, length_bonus=1.0)
cfg = ConformerConfig(d_model=144, n_heads=4, causal=False)       # ablations: use_conv, macaron, activation, ...
build_task_prefix("ar", task="transcribe")                 # ['<|startoftranscript|>', '<|ar|>', ...]
```

**Hybrid acoustic scoring and neural codecs:**

```python
from asrkit.acoustic import HybridScorer, state_priors
from asrkit.sequence import transducer_align
from asrkit.codec import (CodecConfig, NeuralCodec, codec_bit_rate, rvq_encode, train_rvq_codebooks,
                          codec_zero_shot_generate)

scorer = HybridScorer(network_log_posteriors, state_priors(alignments, n_states))   # posterior / prior for any HMM routine
log_obs = scorer.log_likelihoods(features)                                          # (T, S), feed to hmm.forward / hmm.viterbi
symbols, log_p = transducer_align(joint_log_probs, label_ids)                       # best grid path (max in place of sum)

codec_bit_rate(frame_rate=75, n_codebooks=8, codebook_size=1024)                    # 6000 bit/s
books = train_rvq_codebooks(latents, n_codebooks=4, codebook_size=64, rng=0)        # k-means, stage by stage
codes = rvq_encode(latents, books).ids                                              # (T, 4) integers
codec = NeuralCodec(CodecConfig(sample_rate=24000, n_codebooks=8))                  # encoder + RVQ + decoder (random weights)
ids = codec.encode(waveform); wav = codec.decode(ids)                               # sound -> integers -> sound
new = codec_zero_shot_generate(ar_step_fn, nar_step_fn, phonemes, prompt_phonemes, prompt_codes, eos=1024)   # prompted codec LM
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
| `asrkit.text` | text normalisation (incl. diacritic and Arabic-letter handling), `CharTokenizer`, `WordTokenizer`, save/load, `NgramLM`, multi-task prompt and time tokens, machine-transcript / duplicate / contamination filters |
| `asrkit.data` | `Utterance` manifests (JSON-lines, Kaldi directories), `SpeechDataset`, padding, bucketed batching, `filter_weak_pairs` for scraped corpora |
| `asrkit.hmm` | `HMM`, `forward`, `backward`, `forward_backward`, `viterbi`, Baum–Welch (`DiscreteHMM`), forced alignment, exhaustive reference implementations |
| `asrkit.gmm` | Gaussian densities, k-means, diagonal-covariance `DiagonalGMM` with EM |
| `asrkit.acoustic` | `GMMHMM` (Viterbi and Baum–Welch training), `IsolatedWordRecognizer`, `FrameScorer` protocol, hybrid DNN–HMM scoring (`HybridScorer`, `state_priors`, scaled likelihoods) |
| `asrkit.sequence` | CTC (collapse, feasibility `T >= U + R`, lattice forward/backward, loss, gradients, batch loss, Viterbi alignment, brute-force reference) and transducer (grid forward/backward, loss, gradients, Viterbi grid path `transducer_align`), token cross-entropy |
| `asrkit.neural` | forward-pass blocks in NumPy: conv / depthwise conv, masks (causal, chunked), attention (absolute and relative positions), LSTM / BiLSTM, subsampling arithmetic, cost model, Conformer block and encoder with ablation switches, transducer prediction + joint networks, transposed convolution, convolutional codec encoder / decoder |
| `asrkit.decoding` | CTC greedy / prefix beam search / beam search with language-model fusion / n-best rescoring, transducer greedy and beam search, attention-decoder greedy and beam search, temperature / top-k / nucleus sampling, language identification, long-form windowed decoding |
| `asrkit.codec` | bit-rate arithmetic, vector quantisation (nearest codeword, straight-through gradient, commitment loss, running-average codebook update), residual quantisation, codec losses (time, multi-scale mel, hinge adversarial, feature matching), `NeuralCodec` (encoder + RVQ + decoder), prompted codec language-model generation (autoregressive first codebook, parallel remaining codebooks) |
| `asrkit.evaluation` | WER / CER, corpus WER, error counts and alignment display, real-time factor, hallucination rate and repetition measures, per-group rates, macro / weighted averages |
| `asrkit.experiments` | sample-rate / bit-depth degradation sweeps |
| `asrkit.linguistics` | phones, syllables, pronunciation `Lexicon` |

### Design notes

* **One emission interface.** All HMM algorithms take `log_pi`, `log_A` and a `log_obs` matrix of shape
  `(T, N)` holding `log b_j(x_t)`. They do not care whether it comes from a lookup table, a Gaussian
  mixture or a neural network, so new acoustic models plug into the same `forward`, `viterbi`
  and `forced_align`.
* **Log-domain arithmetic** throughout, so long utterances do not underflow.
* **Forward-pass `neural`.** The `neural` blocks are reference implementations (no training): weights are plain
  arrays, so they can be filled from any framework and used to check or inspect a model.
* **Framework-agnostic.** Everything is plain NumPy; feature matrices are `(T, D)` arrays and batches
  are padded arrays plus length vectors, ready to hand to any deep-learning framework.

## License

TBD.

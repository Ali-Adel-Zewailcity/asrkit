# Contributing to asrkit

Thank you for helping improve asrkit. This guide is written for human contributors **and** for AI coding
tools. The short, imperative version of these rules is in [`AGENTS.md`](AGENTS.md); this document explains the
reasoning and the details.

## 1. What belongs in this package

asrkit provides **general-purpose building blocks for automatic speech recognition**: audio I/O and
preprocessing, signal analysis, feature extraction, text handling, data pipelines, classical and hybrid models
(HMM/GMM, DNN-HMM), CTC / transducer objectives, forward-pass network blocks, decoding, evaluation and
neural-codec building blocks. Each piece is a small, reusable, framework-agnostic function or class.

Good contributions: new features/augmentations/decoders/metrics, new acoustic-model back-ends, bug fixes,
performance improvements, better docs and tests.

Probably out of scope (open an issue first): deep-learning model definitions or training loops that depend on a
specific framework, large pretrained models, datasets or downloads, GUI/web code.

## 2. Getting set up

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"            # numpy, scipy, soundfile, matplotlib
pip install -e ".[dev]"            # pytest
python -m pytest -q                # must pass before you start and before you finish
```

Supported Python: **3.9 or newer**. Do not use syntax or standard-library features that need a newer version.

## 3. Project map and dependency rules

```
asrkit/
├── config.py        default constants
├── utils/           log-domain math (logsumexp, safe_log)                       leaf
├── dsp/             sampling, windows, framing, pitch/formants, synthesis       leaf
├── linguistics/     phones, syllables, pronunciation lexicon                    leaf
├── text/            normalisation, tokenizers, n-gram LM, task tokens, quality filters  leaf
├── evaluation/      WER / CER, error analysis, hallucination, aggregates        leaf
├── sequence/        CTC / transducer lattices, losses, gradients, alignments    -> utils
├── hmm/             HMM algorithms, forced alignment                            -> utils
├── gmm/             Gaussians, k-means, mixtures                                -> utils
├── decoding/        CTC (greedy, beam, LM fusion), transducer, attention, sampling, long-form -> utils, sequence
├── neural/          forward-pass conv / attention / LSTM / Conformer / transducer / codec nets -> utils, sequence
├── audio/           I/O, preprocessing, VAD, augmentation                       -> dsp
├── features/        spectral features, FrontEnd, normalisation, SpecAugment     -> audio, dsp, config
├── data/            manifests, datasets, batching, weak-supervision filtering   -> audio, text
├── acoustic/        GMM-HMM, hybrid DNN-HMM scorer, recogniser, scorer protocols -> hmm, gmm, utils
├── codec/           bit rates, VQ / RVQ, codec losses, codec model, codec-LM generation -> neural, decoding, features, gmm, utils
├── experiments/     robustness sweeps                                           -> dsp, evaluation
└── visualization.py optional plots (matplotlib imported lazily)
```

**Rules**

* Dependencies point *down* the list above only. **No import cycles**, and a "leaf" package must not import
  another sub-package. If you need to break this rule, the code probably belongs somewhere else.
* Library code never imports from `examples/`, `Learn/`, or tests.
* Every sub-package re-exports its public names in `__init__.py` and lists them in `__all__`.

## 4. Before you change anything: analyze first

Spend a few minutes on this; it prevents most bad changes.

1. **Read** the module you will touch, its neighbours in the same sub-package, and the sub-package `__init__.py`.
2. **Search for usages** (`grep -rn "function_name" .`) of anything you rename, change or remove, including
   `Learn/`, the README and docs. Callers inside the package must be updated in the same change.
3. **Find an existing way first.** Is there already a function that does this, or a close one you can extend?
   Do not duplicate logic across sub-packages.
4. **Decide the layer.** Use the map in section 3 to choose the sub-package; check the new imports respect it.
5. **Identify the contract**: input/output shapes, dtypes, units, error behaviour (section 5). Match the
   neighbours.
6. **Check compatibility.** Will existing callers still work? If not, see section 9.
7. **Plan the tests** (section 7) before writing the code.

## 5. Conventions the code must follow

### Data
| Thing | Convention |
|---|---|
| Waveform | float array in `[-1, 1]`; `(n,)` mono, `(n, channels)` multi-channel; sample rate passed separately |
| Features | `(T, D)`: frames first |
| Batches | zero-padded arrays `(B, T_max, ...)` plus length vectors `(B,)` |
| Time | seconds in public parameters (`duration`, `offset`, `*_s`); milliseconds only where named `*_ms`; samples only where named `*_samples` |
| Frequencies | Hz |
| Frame rate | default 25 ms window, 10 ms hop at 16 kHz (see `config.py`) |
| Token ids | `<blank>` = 0 when present (CTC convention) |

### The emission interface and log domain
HMM-style algorithms take `log_pi`, `log_A` and a **`log_obs` matrix `(T, N)`** with
`log_obs[t, j] = log b_j(x_t)`. They must stay independent of how emissions are computed. Do all
probability arithmetic in the **log domain** (`utils.logmath.logsumexp`, `safe_log`); never multiply long
chains of probabilities.

### Code style
* `from __future__ import annotations` at the top of every module; full type hints on public functions.
* Docstrings: one summary line, then parameters/returns where not obvious. Say what the function does and
  its shapes; do **not** reference courses, lectures, assignments or other external teaching material.
* No `print` in library code (use return values; use `warnings.warn` for recoverable issues).
* Raise `ValueError` for bad arguments with a message that says what was expected; `RuntimeError` for a
  missing optional dependency, with the `pip install` hint.
* Do not mutate inputs; return new arrays (or document an explicit `inplace`).
* Randomness takes an `rng` argument (a seed or `numpy.random.Generator`); never use the global NumPy state.
* No hidden global state, no module-level side effects, no hard-coded absolute paths.
* Public names: `snake_case` functions, `CamelCase` classes, no leading underscore. Private helpers start with `_`.
* Prefer vectorised NumPy. Loops are fine for dynamic programming (trellises, edit distance) where the
  recursion is inherent; keep them simple and correct first.
* Handle edge cases deliberately: empty input, input shorter than one frame, a single frame, silence,
  NaN/inf, mono vs multi-channel.

### Dependencies
* The core depends on **NumPy and SciPy only**. Do not add a required dependency without maintainer approval.
* Optional dependencies (`soundfile`, `matplotlib`, ...) are imported **lazily inside the function** that needs
  them, with a helpful error if missing, and declared under `[project.optional-dependencies]`.
* No deep-learning frameworks in the core package. Interoperate through plain NumPy arrays.

## 6. Recipes

**Add a function to an existing sub-package**
1. Put it in the module that matches its topic (or create a new module in the right sub-package).
2. Add tests, then export it in the sub-package `__init__.py` and `__all__`.
3. Add a row to the README table if it is a headline capability.

**Add a feature type to `FrontEnd`**: implement the computation as a standalone function in `features/`,
add a `FrontEnd` method and a `kind` in `FrontEnd.__call__`, and add any new option to `FrontEndConfig`
with a default that keeps existing behaviour unchanged.

**Add an acoustic model / emission model**: provide `log_likelihoods(X) -> (T, S)` (the `FrameScorer`
protocol in `acoustic/base.py`). For whole-utterance scorers implement `score` and `viterbi_score`
(`UtteranceScorer`) so `IsolatedWordRecognizer` works. Do not change the HMM algorithms to suit a model.

**Add a tokenizer**: subclass `text.Tokenizer` (`split`, `join`, `_config`, `_from_dict`), register its `kind`
in `Tokenizer.load`, and test the save/load round trip.

**Add an augmentation**: put waveform operations in `audio/augment.py` and feature operations in
`features/augment.py`. Take an `rng`, never modify the input, keep the output length well defined.

**Add a decoder**: put it in `decoding/`. CTC decoders take `(T, V)` log-probabilities. Decoders for models with a
prediction network or an attention decoder take plain callables (`predict_fn`, `joint_fn`, `step_fn`) so no network
class is needed. Validate against a brute-force or reference implementation on small problems.

**Add a training objective**: put the lattice and loss in `sequence/`, in the log domain, with a gradient function
checked against finite differences and a brute-force reference for small sizes. It takes log-probabilities or
logits as plain arrays, never a framework tensor.

**Add a codec component**: put quantisers, bit-rate arithmetic, losses and codec-token generation in `codec/`.
Losses take plain arrays (a discriminator's scores and feature maps are inputs, not classes). Generation
functions take plain callables for the networks (`ar_step_fn`, `nar_step_fn`). Test against a hand-worked example
(e.g. one vector through two codebooks), a brute-force nearest codeword, finite differences for any gradient, and
length/shape rules of the networks. Convolutional codec networks stay in `neural/codec_nets.py`.

**Add a hybrid-model scorer**: implement `log_likelihoods(X) -> (T, S)` (see `acoustic/hybrid.py`); the posterior
-> scaled-likelihood conversion happens there, the HMM algorithms stay unchanged.

**Add a sampler**: put it in `decoding/sampling.py`; take an `rng`, accept `step_fn(tokens) -> log_probs`, and test the
sampled frequencies against the distribution with a fixed seed.

**Add a network block**: put it in `neural/` as a pure function of arrays and a parameter dict (forward pass only,
`init_*` helpers take an `rng`). Test shapes, causality / masking behaviour and invariances; no training code.

**Add a language model**: implement the `text.LanguageModel` protocol (`log_prob(history, token)`,
`end_log_prob(history)`) and test that probabilities sum to 1.

**Add an audio format/back-end**: extend `audio/io.py`; keep WAV working without extras; import the extra lazily.

**Add a new sub-package**: only after agreeing the scope in an issue. It needs its own place in the
dependency map above, an `__init__.py` with `__all__`, an entry in `asrkit/__init__.py`, and tests.

## 7. Testing

Tests live in `tests/`, mirroring the package (`tests/sequence/test_ctc.py`, ...). `pyproject.toml` sets
`testpaths` and `pythonpath`, so `python -m pytest -q` works from the repository root. Test file names must be
unique across folders (no `__init__.py` files in `tests/`).

A change is not done until tests cover it. Prefer these kinds of check, in this order:

1. **Known values**: a hand-computed or textbook example.
2. **Reference implementation**: compare a fast algorithm with a slow, obviously-correct one
   (brute-force enumeration, `numpy.fft`, direct formula). See `hmm/reference.py` and
   `sequence.ctc_brute_force_log_prob`. Gradients: compare with central finite differences.
3. **Properties**: output shapes, EM log-likelihood never decreases, probabilities sum to 1, round trips
   (save/load, encode/decode), invariances (e.g. adding silence does not change speech segments).
4. **Edge cases**: empty/short/silent input, single frame, mono vs stereo, boundary parameter values.
5. **Determinism**: same seed, same result.

Practical rules: use `tmp_path` for files; no network; no large binary fixtures (synthesise audio with
`asrkit.dsp.synthesis`); tests for optional dependencies use `pytest.importorskip`; keep the whole suite fast
(seconds).

## 8. Documentation

* Every public function/class has a docstring (section 5).
* If you add or rename a headline capability, update the README table.
* If you change behaviour that the tutorial uses, update `Learn/asrkit_tutorial.ipynb` and re-execute it so the
  stored outputs are current and error-free:
  `jupyter nbconvert --to notebook --execute --inplace Learn/asrkit_tutorial.ipynb`.
  Keep it deterministic (fixed seeds), self-contained (synthetic data), fast, free of absolute paths and
  warnings, and do not make it much larger (avoid many large figures).

## 9. Versioning and compatibility

The project follows semantic versioning; the version lives in `asrkit/__init__.py` (`__version__`).

* Do not silently change behaviour, defaults, shapes or return types of public API.
* Adding an optional parameter with a backward-compatible default is fine (minor version).
* Renaming/removing public API is a breaking change (major version): deprecate first (keep the old name,
  `warnings.warn(..., DeprecationWarning, stacklevel=2)`), and remove it in a later release.
* Bug fixes that change numerical output must say so in the PR description.

## 10. Things to avoid

* Referencing courses, lectures, assignments or one specific example dataset in library code or docstrings.
* Code that only works for a toy example (hard-coded vocabularies, sizes, words, file names).
* New required dependencies; top-level imports of optional dependencies.
* Sweeping refactors, reformatting or renames unrelated to the change; unrelated edits in the same PR.
* Deleting or weakening tests to make a change pass.
* Probability-domain products over long sequences; mutating input arrays; global random state.
* Committing large files, model weights, datasets, notebook output with absolute paths or secrets.
* Leaving debugging prints, commented-out code or `TODO`s without an issue number.

## 11. Pull request checklist

- [ ] Analysed first (section 4); the change is as small as it can be and does one thing.
- [ ] Respects the dependency map; no import cycles; works on Python 3.9.
- [ ] Type hints and docstrings; no course/lecture references; no `print`.
- [ ] Public names exported in `__init__.py` and `__all__`.
- [ ] Tests added or updated, and `python -m pytest -q` passes.
- [ ] Backward compatible, or a deprecation path / version bump is included.
- [ ] README and `Learn/` notebook updated if behaviour or headline API changed (notebook re-executed).
- [ ] `python -m build --wheel` succeeds, and `import asrkit` works in a clean environment.
- [ ] PR description states what changed, why, and how it was verified.

## 12. Notes for AI coding tools

Read `AGENTS.md` first and follow it. In addition:

* **Do not invent APIs.** Open the module and check that a function, parameter or file exists before using it.
* **Run what you write.** Execute the tests and the code; never claim something passes or works without
  running it, and report the actual command and result.
* **Stay in scope.** Make the smallest change that satisfies the request; do not touch unrelated files.
* **Ask when unsure**, especially for the cases listed in `AGENTS.md` under "Ask before".
* **State assumptions** and anything you could not verify.

## 13. Reporting bugs

Include: what you did (a minimal snippet, preferably with synthetic audio), what you expected, what happened
(full traceback), and your versions (`python`, `numpy`, `scipy`, `asrkit.__version__`, OS).

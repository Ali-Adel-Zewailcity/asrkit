# Rules for AI assistants working on asrkit

Follow these rules in every task on this repository. They are deliberately short; the reasoning and the
recipes are in `CONTRIBUTING.md`. If a rule here conflicts with a request, say so and ask before proceeding.

## 1. Project in one paragraph
`asrkit` is a general-purpose Python library of building blocks for automatic speech recognition (audio, DSP,
features, text, data, HMM/GMM and hybrid models, CTC/transducer objectives, neural encoder blocks, decoding, evaluation, neural-codec building blocks). It is meant to be published on PyPI and used
inside larger ASR projects. Core dependencies: **NumPy and SciPy only**. Python **>= 3.9**.

## 2. Workflow (always, in this order)
1. **Understand**: restate the goal in one or two sentences. If it is ambiguous, ask one focused question.
2. **Analyse**: read the target module, its sub-package `__init__.py`, and its callers (`grep` for usages,
   including `Learn/` and the README). Look for existing functionality before writing new code.
3. **Plan**: decide which sub-package it belongs to (see the map) and the smallest change that works.
4. **Implement** following the rules below.
5. **Verify**: run the tests and the code you wrote. Never claim success without running something.
6. **Report**: what changed, which files, how it was verified (commands + results), assumptions, open issues.

## 3. Architecture (dependencies point down only; no cycles)
`utils, dsp, linguistics, text, evaluation` (leaves) → `sequence, hmm, gmm` (use `utils`) →
`decoding` (uses `utils`, `sequence`) · `neural` (uses `utils`, `sequence`) →
`audio` (uses `dsp`) → `features` (uses `audio`, `dsp`) → `data` (uses `audio`, `text`) →
`acoustic` (uses `hmm`, `gmm`, `utils`) · `codec` (uses `neural`, `decoding`, `features`, `gmm`, `utils`) ·
`experiments` (uses `dsp`, `evaluation`) · `visualization` (optional).

Where new code goes: file/waveform handling → `audio`; signal measurements → `dsp`; spectral/mel/MFCC/feature
transforms → `features`; text/tokens → `text`; manifests/datasets/batching → `data`; state-sequence algorithms →
`hmm`; alignment-free objectives (CTC, transducer lattices, losses, gradients) → `sequence`; densities/mixtures/
clustering → `gmm`; trainable acoustic models → `acoustic`; forward-pass network blocks (conv, attention, LSTM,
Conformer, prediction/joint networks, codec encoder/decoder networks, masks, subsampling arithmetic) → `neural`; language models, task tokens and
transcript-quality heuristics → `text`; output decoding (CTC, transducer, attention, sampling, long-form) → `decoding`;
bit rates, vector / residual quantisation, codec losses, the assembled codec model and codec-token language-model generation → `codec`;
posterior-to-likelihood conversion for hybrid models → `acoustic`;
metrics (WER, hallucination, aggregates) → `evaluation`.

## 4. MUST
**Scope**
- Make the smallest change that satisfies the request. Touch only what the task needs.
- Update every caller of anything you rename or change, in the same change.

**API**
- Export public names in the sub-package `__init__.py` and `__all__`.
- Keep behaviour, defaults, shapes and return types of existing public API unchanged unless explicitly asked.
  New parameters get backward-compatible defaults.
- Deprecate before removing (`DeprecationWarning`, keep the old name for a release).

**Code**
- `from __future__ import annotations` in every module; type hints on public functions; Python 3.9 compatible.
- A docstring on every public function/class: summary line, then parameters/returns/shapes when not obvious.
- Conventions: waveform = float `[-1, 1]`, `(n,)` mono / `(n, channels)`; features `(T, D)`; time in seconds
  (`*_ms` / `*_samples` only when named so); frequencies in Hz; `<blank>` = id 0 in tokenizers.
- HMM-style algorithms take `log_pi`, `log_A`, and `log_obs` `(T, N)`; do all probability maths in the log
  domain (`utils.logmath`).
- Randomness only through an `rng`/`seed` argument; never mutate inputs; no module-level side effects.
- Raise `ValueError` (bad argument) / `RuntimeError` (missing optional dependency, with install hint) with clear messages.
- Handle edge cases: empty input, shorter than one frame, silence, single frame, mono vs multi-channel.

**Dependencies**
- Optional dependencies (`soundfile`, `matplotlib`, ...) are imported lazily inside the function that uses them.

**Tests and verification**
- Add or update tests under `tests/` (mirror the package layout, e.g. `tests/sequence/test_ctc.py`) for every
  behaviour change. Prefer known values, comparison with a slow reference implementation, properties, edge cases.
- Run `python -m pytest -q` before reporting. If something cannot be run, say exactly that.
- If behaviour used by `Learn/asrkit_tutorial.ipynb` changes, update and re-execute the notebook
  (`jupyter nbconvert --to notebook --execute --inplace Learn/asrkit_tutorial.ipynb`); it must run without errors.

**Provenance**
- When an algorithm follows a published paper in details that a reader could not infer (loss definitions, mel bins, window sizes, training/inference recipe), say so in the docstring by paper/model name and state every choice that is ours. Never present remembered paper details as facts about the code you cannot check; look them up or flag them.

## 5. MUST NOT
- Mention courses, lectures, assignments, slides or specific example datasets in library code or docstrings (published model/paper names are fine when they explain a design).
- Add training loops or framework-specific model code to `neural` or `codec` (forward-pass NumPy only; weights are plain arrays; discriminators and language-model networks are passed in as arrays or callables).
- Add code that only works for a toy example (hard-coded words, vocabularies, sizes, file names, paths).
- Add a required dependency; add a deep-learning framework to the core; import optional dependencies at module top level.
- Use `print` in library code; leave debug code, commented-out code, or `TODO`s without an issue reference.
- Multiply long chains of probabilities; use global random state; modify input arrays in place.
- Introduce import cycles or make a leaf package import another sub-package.
- Delete, skip or weaken tests to make a change pass; edit tests only to match intended new behaviour.
- Invent functions, parameters, files or package versions: open the code/documentation and check.
- Reformat, reorganise or rename unrelated code; mix unrelated changes in one change set.
- Commit data files, model weights, secrets, or absolute local paths.
- Claim that code works, passes, or is fast without having run/measured it.

## 6. Ask before (stop and get confirmation)
- Any breaking change to public API, or changing defaults that alter numerical output.
- Adding a dependency (required or optional), a new sub-package, or a new top-level module (a new sub-package
  also needs a line in the map above, in `CONTRIBUTING.md` and in `asrkit/__init__.py`).
- Renaming/removing public names or moving code between sub-packages.
- Changing packaging metadata, the distribution name, the version, supported Python versions, or the license.
- Deleting files or tests, or anything destructive/irreversible.
- The request is ambiguous in a way that changes the design, or conflicts with these rules.

## 7. Definition of done
- [ ] Analysis done; the change is minimal and in the right sub-package; no import cycles.
- [ ] Types + docstrings; public names exported; Python 3.9-compatible; no prints; no course/lecture wording.
- [ ] Tests written/updated and `python -m pytest -q` passes (actual output seen).
- [ ] Backward compatible, or deprecation/version change agreed.
- [ ] README table and `Learn/` notebook updated if headline behaviour changed; notebook re-executed.
- [ ] `import asrkit` works in a clean environment; `python -m build --wheel` still succeeds if packaging was touched.

## 8. How to respond
Be concise and concrete. Lead with the result, then give: **Changes** (files and one line each),
**Verification** (commands run and their results), **Assumptions / limitations**, **Suggested follow-ups**.
Show code only where it helps. Never hide a failed check: report it and the next step.

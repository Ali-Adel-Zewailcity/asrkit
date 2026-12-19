# asrkit

Building blocks for automatic speech recognition written in Python using NumPy and SciPy.

* **Audio and DSP**: loading, resampling, preprocessing, signal measurements, synthesis and waveform augmentation.
* **Features**: Fourier transforms, spectrograms, mel filterbanks, MFCCs, normalization, context and SpecAugment.
* **Text and data**: text normalization, tokenizers, language models, manifest handling, datasets, batching and corpus filtering.
* **Classical acoustic models**: HMM algorithms, Viterbi and Baum–Welch training, Gaussian mixtures, isolated-word recognition and forced alignment.
* **Sequence objectives**: CTC and transducer alignment lattices, losses, gradients and reference algorithms.
* **Neural building blocks**: NumPy forward-pass convolution, attention, LSTM, Conformer encoder, transducer prediction/joint networks and codec encoder/decoder networks.
* **Neural codecs**: bit rates, vector and residual quantisation, codec losses, a codec model and prompted codec language-model generation.
* **Decoding and evaluation**: greedy, beam and sampling search, language-model fusion, attention and long-form decoding, WER/CER, hallucination and robustness sweeps.


## Code documentation

Authoritative code reference for the public packages, modules, classes, attributes, methods, functions, parameters, and return types implemented under `asrkit/`.

Waveforms use shape `(n_samples,)` for mono audio or `(n_samples, n_channels)` for multichannel audio; feature matrices use `(T, D)`. Time is in seconds except explicit milliseconds/sample counts, and frequency is in Hz. Signatures preserve parameter names and defaults from the implementation; types absent from source return annotations are described from returned values.

---

### Package `asrkit`

Top-level package; exposes the sub-packages and directly re-exports `FrontEnd`, `FrontEndConfig`, `HMM`, `DiscreteHMM`, `forward`, `viterbi`, `forward_backward`, `DiagonalGMM`, `GMMHMM`, `IsolatedWordRecognizer`, `wer`.

| Global variable | Type | Description |
|---|---|---|
| `__version__` | str | `"0.3.0"`: package version. |

#### Module `asrkit.config`

Library-wide defaults for sample rate, framing and features.

| Global variable | Type | Description |
|---|---|---|
| `DEFAULT_SAMPLE_RATE` | int | `16000`: default ASR sample rate in Hz. |
| `FRAME_MS` | float | `25.0`: default frame duration in milliseconds. |
| `HOP_MS` | float | `10.0`: default frame hop in milliseconds. |
| `N_FFT` | int | `512`: default Fourier transform size. |
| `N_MELS` | int | `80`: default number of mel filters. |
| `N_MFCC` | int | `13`: default MFCC coefficients (39 with delta and delta-delta). |
| `LOG_EPS` | float | `1e-10`: prevents log of zero when compressing energies. |

#### Module `asrkit.visualization`

Optional plotting helpers using lazily imported Matplotlib. Return axes so callers can modify or display the plots.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `plot_waveform` | `x`, `fs`, `ax=None`, `title="Waveform"` | matplotlib.axes.Axes | Plots samples versus seconds on supplied or current axes; labels time and amplitude. |
| `plot_spectrogram` | `S_db`, `fs`, `hop`, `ax=None`, `title="Spectrogram"` | matplotlib.axes.Axes | `S_db` is `(T, bins)` as returned by `spectrogram_db`. |
| `plot_pitch_contour` | `track`, `ax=None`, `title="Pitch contour (F0)"` | matplotlib.axes.Axes | Plots `PitchTrack.f0` against `PitchTrack.times` on supplied or current axes. |
| `plot_degradation` | `results`, `axes=None` | sequence of matplotlib.axes.Axes | WER against sampling rate and against bit depth (two panels; output of `degradation_sweep`). |

---

### Sub-package `asrkit.audio`

Audio metadata, file loading and saving, waveform preprocessing, VAD, chunking and augmentation. Audio arrays use `(samples,)` for mono or `(samples, channels)` for multichannel audio.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `AudioInfo`, `get_audio_info`, `load_audio`, `save_audio`, `chunk_audio`, `energy_vad`, `pad_or_trim`, `peak_normalize`, `pre_emphasis`, `remove_dc`, `rms_normalize`, `speech_segments`, `to_mono`, `trim_silence`, `add_noise`, `add_white_noise`, `apply_gain`, `apply_rir`, `speed_perturb`, `time_shift`. |

#### Module `asrkit.audio.io`

Audio file reading/writing and metadata. Uses `soundfile` when installed, with SciPy WAV support otherwise; WAV is supported without optional dependencies. Other containers require `soundfile`.

| Global variable | Type | Description |
|---|---|---|
| `PathOrFile` | type alias | `Union[str, os.PathLike[str], BinaryIO]`: path or readable binary file object. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `get_audio_info` | `source: PathOrFile` | AudioInfo | Sample rate, length and channel count without decoding the whole file when possible. |
| `load_audio` | `source: PathOrFile`, `target_fs: int \| None = None`, `mono: bool = True`, `offset: float = 0.0`, `duration: float \| None = None`, `dtype=np.float32` | tuple[np.ndarray, int] | Load audio -> `(samples, sample_rate)`. Parameter details: source : path or binary file object. target_fs : resample to this rate (e.g. 16000); `None` keeps the original. mono : average channels down to one. offset, duration : read only `[offset, offset + duration)` seconds. dtype : output dtype (default float32). |
| `save_audio` | `path`, `x`, `fs: int`, `bits: int = 16`, `format: str \| None = None` | None | Write float samples in `[-1, 1]` (clipped). The container is taken from the file extension. Without `soundfile` only 16/32-bit PCM WAV is available. |

**Class `AudioInfo`** (frozen dataclass): Metadata for one audio recording, immutable.

`AudioInfo(sample_rate, n_samples, n_channels)`.

| Attribute | Type | Description |
|---|---|---|
| `sample_rate` | int | Sample rate in Hz. |
| `n_samples` | int | Number of samples per channel. |
| `n_channels` | int | Number of audio channels. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `duration` | property | float | Length in seconds. |

#### Module `asrkit.audio.ops`

Waveform preprocessing: channel/level handling, silence trimming, voice activity detection, chunking.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `to_mono` | `x` | np.ndarray | Average `(n, channels)` audio down to `(n,)`; 1-D input is returned unchanged. |
| `remove_dc` | `x` | np.ndarray | Subtract the mean (DC offset). |
| `pre_emphasis` | `x`, `coeff: float = 0.97` | np.ndarray | `y[n] = x[n] - coeff * x[n-1]` (boosts high frequencies). |
| `peak_normalize` | `x`, `peak: float = 1.0` | np.ndarray | Scale so that the largest absolute sample equals `peak`. |
| `rms_normalize` | `x`, `target_dbfs: float = -20.0` | np.ndarray | Scale to a target RMS level in dB relative to full scale (1.0). |
| `pad_or_trim` | `x`, `length: int`, `value: float = 0.0` | np.ndarray | Cut or right-pad a 1-D signal to exactly `length` samples. |
| `energy_vad` | `x`, `fs: float`, `frame_ms: float = 25.0`, `hop_ms: float = 10.0`, `top_db: float = 35.0`, `threshold_db: float \| None = None`, `floor_db: float = -80.0`, `min_speech_ms: float = 100.0`, `min_silence_ms: float = 150.0` | np.ndarray | Frame-level energy-based voice activity detection -> boolean mask (one entry per frame). A frame is speech when its RMS is within `top_db` of the loudest frame (or above the absolute `threshold_db` in dBFS if given) and above `floor_db` dBFS, so digital silence is never speech. Silence gaps shorter than `min_silence_ms` are bridged and speech runs shorter than `min_speech_ms` are dropped. |
| `speech_segments` | `x`, `fs: float`, `frame_ms: float = 25.0`, `hop_ms: float = 10.0`, `**vad_kwargs` | list[tuple[int, int]] | Speech regions as `[(start_sample, end_sample), ...]` (end exclusive). |
| `trim_silence` | `x`, `fs: float`, `top_db: float = 35.0`, `**vad_kwargs` | tuple[np.ndarray, tuple[int, int]] | Strip leading/trailing silence -> `(trimmed, (start_sample, end_sample))`. |
| `chunk_audio` | `x`, `fs: float`, `chunk_s: float`, `overlap_s: float = 0.0`, `pad_last: bool = True` | tuple[np.ndarray, np.ndarray] | Split into fixed-length chunks -> `(chunks (n_chunks, chunk_len), start_samples)`. With `pad_last` the final chunk is zero-padded; otherwise trailing samples are dropped. |

#### Module `asrkit.audio.augment`

Waveform-level data augmentation for robust training.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `apply_gain` | `x`, `gain_db: float`, `clip: bool = False` | np.ndarray | Scale by `gain_db` decibels. |
| `add_noise` | `x`, `noise`, `snr_db: float`, `rng=None` | np.ndarray | Mix `noise` into `x` at a given signal-to-noise ratio (dB). The noise is tiled/cropped to the length of `x` (random start offset when it is longer). |
| `add_white_noise` | `x`, `snr_db: float`, `rng=None` | np.ndarray | Add Gaussian white noise at the given SNR. |
| `speed_perturb` | `x`, `factor: float` | np.ndarray | Change speed (and pitch) by resampling: `factor > 1` is faster/shorter, `< 1` slower/longer. |
| `time_shift` | `x`, `shift: int` | np.ndarray | Shift by `shift` samples (positive = later), filling with zeros; length is preserved. |
| `apply_rir` | `x`, `rir`, `keep_level: bool = True` | np.ndarray | Convolve with a room impulse response (reverberation); output has the length of `x`. |

---

### Sub-package `asrkit.dsp`

Digital signal processing primitives: waveforms, sampling, quantization, windows, framing, acoustic measurements and source-filter synthesis.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `time_axis`, `sine_wave`, `additive_synthesis`, `period_from_frequency`, `frequency_from_period`, `harmonics`, `peak_amplitude`, `rms`, `intensity`, `power_to_db`, `amplitude_to_db`, `intensity_db`, `scale_volume`, `nyquist_frequency`, `minimum_sampling_rate`, `can_represent`, `alias_frequency`, `sample_function`, `resample`, `decimate_naive`, `n_levels`, `quantize`, `to_int_samples`, `signal_to_noise_db`, `quantization_snr_db`, `rectangular`, `hamming`, `hann`, `get_window`, `apply_window`, `samples_from_ms`, `num_frames`, `frame_signal`, `frame_times`, `rms_contour`, `intensity_contour_db`, `PitchTrack`, `estimate_f0_frame`, `pitch_contour`, `mask_to_segments`, `lpc`, `levinson_durbin`, `estimate_formants`, `impulse_train`, `resonator`, `synth_vowel`, `fricative_noise`, `silence`, `concat_segments`. |

#### Module `asrkit.dsp.waveform`

Waveform basics: tones, period/frequency, RMS, intensity and decibel conversions.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `time_axis` | `n_samples: int`, `fs: float` | np.ndarray | Time in seconds of each sample: `n / fs`. |
| `sine_wave` | `freq: float`, `duration: float`, `fs: float`, `amplitude: float = 1.0`, `phase: float = 0.0` | np.ndarray | A pure tone `y = A sin(2 pi f t + phase)`. |
| `additive_synthesis` | `freqs`, `amps`, `duration: float`, `fs: float` | np.ndarray | Sum of sines: any waveform can be written as a sum of sine waves. |
| `period_from_frequency` | `freq` | float or np.ndarray | `T = 1 / f` (seconds). A 440 Hz tone repeats every ~2.27 ms. |
| `frequency_from_period` | `period` | float or np.ndarray | `f = 1 / T` (Hz). |
| `harmonics` | `f0: float`, `fs: float` | np.ndarray | Integer multiples of F0 below the Nyquist frequency. |
| `peak_amplitude` | `x` | float | Returns the maximum absolute sample value; input must be nonempty. |
| `rms` | `x` | float | Root-mean-square amplitude: the standard frame-level intensity measure. |
| `intensity` | `x` | float | Mean power, proportional to amplitude squared (`I ~ A^2`). |
| `power_to_db` | `p`, `ref: float = 1.0`, `eps: float = 1e-20` | float or np.ndarray | `10 log10(p / ref)`. A 1000x power ratio is 30 dB. |
| `amplitude_to_db` | `a`, `ref: float = 1.0`, `eps: float = 1e-10` | float or np.ndarray | `20 log10(\|a\| / ref)` (amplitude squared = power, hence 20). |
| `intensity_db` | `x`, `ref: float = 1.0` | float | Intensity of a signal in dB relative to `ref` (power reference). |
| `scale_volume` | `x`, `gain: float` | np.ndarray | The volume knob: same shape, different size. |

#### Module `asrkit.dsp.sampling`

Digitisation: sampling-rate conversion, Nyquist/aliasing, quantisation.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `nyquist_frequency` | `fs: float` | float | Highest frequency a sampling rate can hold: `fs / 2`. |
| `minimum_sampling_rate` | `f_max: float` | float | Nyquist rule: `fs` must *exceed* `2 f_max`. |
| `can_represent` | `freq: float`, `fs: float` | bool | Returns whether `freq < fs / 2`; the exact Nyquist frequency is excluded. |
| `alias_frequency` | `freq`, `fs` | float or np.ndarray | Where a component above Nyquist folds to: `\|f - k fs\|` with the nearest k. Example: fs = 11 Hz, a 9 Hz wave shows up as `\|9 - 11\| = 2` Hz. |
| `sample_function` | `fn`, `duration: float`, `fs: float` | np.ndarray | Measure a continuous-time function `fn(t)` at regular intervals. |
| `resample` | `x`, `fs_in: int`, `fs_out: int`, `axis: int = 0` | np.ndarray | Band-limited rational resampling (anti-alias filter included) along `axis`. |
| `decimate_naive` | `x`, `factor: int` | np.ndarray | Keep every `factor`-th sample with NO anti-alias filter (shows aliasing). |
| `n_levels` | `bits: int` | int | `n` bits represent `2**n` distinct amplitude levels. |
| `quantize` | `x`, `bits: int` | np.ndarray | Round each sample (in [-1, 1]) to the nearest of `2**bits` levels. Returns floats in [-1, 1) so the result can be fed straight back to a model. |
| `to_int_samples` | `x`, `bits: int = 16` | np.ndarray | The integer codes a `bits`-bit recorder would store. |
| `signal_to_noise_db` | `clean`, `noisy` | float | Computes signal-to-noise ratio from clean signal power divided by squared error power; returns infinity if error power is zero. |
| `quantization_snr_db` | `x`, `bits: int` | float | SNR caused by rounding to `bits` bits (16-bit: noise is inaudible). |

#### Module `asrkit.dsp.windows`

Window functions: rectangular, Hamming, Hann.

| Global variable | Type | Description |
|---|---|---|
| `WINDOWS` | dict[str, Callable] | Window constructor registry: `rectangular`, `rect`, `boxcar` → rectangular; `hamming` → Hamming; `hann`, `hanning` → Hann. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `rectangular` | `L: int` | np.ndarray | Keep the samples as they are: 1 inside the frame (causes leakage). |
| `hamming` | `L: int`, `periodic: bool = True` | np.ndarray | `0.54 - 0.46 cos(2 pi n / L)` (periodic form, as in librosa). `periodic=False` divides by `L - 1` instead (symmetric form). |
| `hann` | `L: int`, `periodic: bool = True` | np.ndarray | `0.5 - 0.5 cos(2 pi n / L)`. |
| `get_window` | `name: str`, `L: int`, `periodic: bool = True` | np.ndarray | Looks up the named window through `WINDOWS` and constructs it with length `L`; invalid names raise `ValueError`. |
| `apply_window` | `frames`, `window` | np.ndarray | Multiply every frame by the window: `y[n] = w[n] s[n]` (broadcasts over frames). |

#### Module `asrkit.dsp.framing`

Framing: cut a signal into short overlapping windows.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `samples_from_ms` | `ms: float`, `fs: float` | int | 25 ms at 16 kHz -> 400 samples; 10 ms -> 160 samples. |
| `num_frames` | `n_samples: int`, `frame_len: int`, `hop: int` | int | `T = 1 + floor((N - L) / H)`; 0 if the signal is shorter than a frame. Example: 32,000 samples, L=400, H=160 -> 198 frames. |
| `frame_signal` | `x`, `frame_len: int`, `hop: int`, `pad_end: bool = False` | np.ndarray | Slice `x` into a `(T, frame_len)` array of overlapping frames. `pad_end=True` zero-pads so that no trailing samples are dropped. |
| `frame_times` | `n_frames: int`, `hop: int`, `fs: float`, `frame_len: int \| None = None`, `center: bool = False` | np.ndarray | Time (s) of each frame's start, or of its centre if `center=True`. |

#### Module `asrkit.dsp.acoustics`

Acoustic measurements: RMS/intensity contours, F0 (pitch) tracking, voicing, LPC formants.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `rms_contour` | `x`, `fs: float`, `frame_ms: float = 25.0`, `hop_ms: float = 10.0` | np.ndarray | Frame-by-frame RMS amplitude (intensity contour). |
| `intensity_contour_db` | `x`, `fs: float`, `frame_ms: float = 25.0`, `hop_ms: float = 10.0` | np.ndarray | Returns framewise RMS converted to dB (relative to unit amplitude). |
| `estimate_f0_frame` | `frame`, `fs: float`, `fmin: float = 75.0`, `fmax: float = 400.0` | tuple[float, float] | Autocorrelation F0 for one frame -> `(f0_hz, strength)`. F0 = 1/T where T is the lag of the strongest autocorrelation peak. |
| `pitch_contour` | `x`, `fs: float`, `frame_ms: float = 40.0`, `hop_ms: float = 10.0`, `fmin: float = 75.0`, `fmax: float = 400.0`, `voicing_threshold: float = 0.3`, `silence_ratio: float = 0.05` | PitchTrack | Frame-by-frame F0 track. F0 exists only where the vocal folds vibrate, so the track breaks (NaN) at voiceless sounds and silence - this is the voiced/unvoiced decision. |
| `mask_to_segments` | `mask` | list[tuple[int, int]] | Boolean mask -> list of `(start, end_exclusive)` runs of True. |
| `levinson_durbin` | `r`, `order: int` | tuple[np.ndarray, float] | Solve the LPC normal equations -> `(a, error)` with `a[0] = 1`. |
| `lpc` | `frame`, `order: int` | np.ndarray | LPC polynomial of a (windowed) frame via the autocorrelation method. |
| `estimate_formants` | `frame`, `fs: float`, `n_formants: int = 3`, `order: int \| None = None`, `fmin: float = 90.0`, `max_bandwidth: float = 400.0`, `preemph: float = 0.97` | np.ndarray | LPC-based formant estimate (F1, F2, ...) in Hz for one *vowel* frame. A lightweight alternative to dedicated tools such as Praat. F1 tracks tongue height, F2 frontness / lip rounding. |

**Class `PitchTrack`** (dataclass): Pitch/voicing measurements at the frame times.

`PitchTrack(f0, voiced, strength, times)`.

| Attribute | Type | Description |
|---|---|---|
| `f0` | np.ndarray | Estimated F0 in Hz; NaN for unvoiced frames. |
| `voiced` | np.ndarray | Boolean voicing mask per frame. |
| `strength` | np.ndarray | Normalized autocorrelation peak per frame (0–1). |
| `times` | np.ndarray | Frame times in seconds. |

#### Module `asrkit.dsp.synthesis`

Source-filter synthesis, useful for generating test signals.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `impulse_train` | `f0: float`, `duration: float`, `fs: float`, `f0_end: float \| None = None` | np.ndarray | Periodic pulses at F0 (optionally gliding linearly to `f0_end`). |
| `resonator` | `x`, `freq: float`, `bandwidth: float`, `fs: float` | np.ndarray | Second-order resonance at `freq` Hz (a single formant), unit DC gain. |
| `synth_vowel` | `f0: float`, `formants`, `duration: float`, `fs: float`, `bandwidths=None`, `f0_end: float \| None = None`, `tilt: float = 0.95` | np.ndarray | Buzz at F0 filtered through formant resonances, e.g. /a/ ~ (750, 1200, 2600). |
| `fricative_noise` | `duration: float`, `fs: float`, `band=(4000.0, 7500.0)`, `seed: int = 0` | np.ndarray | Voiceless /s/-like noise: band-limited turbulence, no F0 at all. |
| `silence` | `duration: float`, `fs: float` | np.ndarray | Returns an all-zero array of the requested duration and sampling rate. |
| `concat_segments` | `*segments` | np.ndarray | Concatenates waveform segments in argument order. |

---

### Sub-package `asrkit.features`

Fourier transforms, STFT/spectrograms, mel filterbanks, MFCCs, normalization, context transforms, feature augmentation and a configurable frontend.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `next_pow2`, `zero_pad`, `dft_naive`, `fft_radix2`, `dft_frames`, `num_bins`, `bin_spacing`, `bin_frequencies`, `leakage_ratio`, `stft`, `magnitude_spectrogram`, `power_spectrogram`, `spectrogram_db`, `hz_to_mel`, `mel_to_hz`, `mel_filterbank`, `apply_filterbank`, `log_compress`, `dct_matrix`, `mfcc_from_log_mel`, `delta`, `add_deltas`, `mean_variance_normalize`, `global_stats`, `apply_global_stats`, `sliding_cmvn`, `rescale_to_unit_range`, `splice`, `stack_frames`, `subsample`, `frequency_mask`, `time_mask`, `spec_augment`, `FrontEnd`, `FrontEndConfig`. |

#### Module `asrkit.features.fourier`

Discrete Fourier transform: reference DFT, radix-2 FFT, bin frequencies, leakage measure.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `next_pow2` | `n: int` | int | Smallest power of two >= n (400 -> 512). |
| `zero_pad` | `x`, `n: int` | np.ndarray | Pad with zeros to length `n` (400 samples -> 512 means 112 zeros). |
| `dft_naive` | `x`, `n_fft: int \| None = None` | np.ndarray | Direct `X[k] = sum_n x[n] exp(-j 2 pi k n / N)` - O(N^2). Read it as: multiply the frame by a probe wave of k cycles per frame and add up. |
| `fft_radix2` | `x` | np.ndarray | Recursive radix-2 FFT - the same DFT in O(N log N). N must be a power of 2. |
| `dft_frames` | `frames`, `n_fft: int`, `method: str = "numpy"` | np.ndarray | One-sided DFT of every row -> `(T, n_fft // 2 + 1)` complex. `method`: `"numpy"` (fast), `"fft"` (own radix-2) or `"naive"`. |
| `num_bins` | `n_fft: int` | int | One-sided spectrum has `N/2 + 1` bins (512 -> 257). |
| `bin_spacing` | `n_fft: int`, `fs: float` | float | Frequency resolution `fs / N` (512 @ 16 kHz -> 31.25 Hz). |
| `bin_frequencies` | `n_fft: int`, `fs: float` | np.ndarray | Centre frequency of each bin: `k * fs / N`. |
| `leakage_ratio` | `x`, `window=None`, `n_fft: int \| None = None`, `half_width: int = 2` | float | Fraction of spectral energy lying outside the main lobe (+- `half_width` bins). 3 cycles/frame sits exactly on a bin (~0 leakage); 3.5 cycles falls between bins and the energy leaks everywhere. Tapering windows reduce far leakage. |

#### Module `asrkit.features.spectrogram`

Short-time Fourier transform and spectrograms.

| Global variable | Type | Description |
|---|---|---|
| `DB_EPS` | float | `1e-10`: default additive epsilon for logarithmic power spectrogram. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `stft` | `x`, `frame_len: int = 400`, `hop: int = 160`, `n_fft: int = 512`, `window: str = "hamming"`, `pad_end: bool = False`, `method: str = "numpy"` | np.ndarray | `X[m, k] = sum_n w[n] x[mH + n] exp(-j 2 pi k n / N)`. Returns a complex `(T, n_fft/2 + 1)` matrix: one row per frame, one column per bin. |
| `magnitude_spectrogram` | `X` | np.ndarray | Elementwise magnitude of complex STFT coefficients. |
| `power_spectrogram` | `X` | np.ndarray | `\|X\|^2` - what the mel filterbank integrates. |
| `spectrogram_db` | `X`, `eps: float = DB_EPS` | np.ndarray | `S[m, k] = 20 log10 \|X[m, k]\|` - quiet parts stay visible. |

#### Module `asrkit.features.mel`

Mel scale, mel filterbank and log compression.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `hz_to_mel` | `f` | float or np.ndarray | `mel(f) = 1127 ln(1 + f / 700)`: 1000 Hz ~ 1000 mel, 8000 Hz ~ 2840 mel. |
| `mel_to_hz` | `m` | float or np.ndarray | Inverse: `f = 700 (exp(mel / 1127) - 1)`. |
| `mel_filterbank` | `n_mels: int`, `n_fft: int`, `fs: float`, `fmin: float = 0.0`, `fmax: float \| None = None`, `fix_empty: bool = True` | np.ndarray | Triangular filterbank as a `(n_bins, n_mels)` matrix `H`. 1. M + 2 points equally spaced in mel between fmin and fmax, converted back to Hz. 2. Filter m is a triangle from point m to m+2 with weight 1 at point m+1. 3. Channel energies for all frames at once: `E = P @ H`. With many channels the lowest filters can be narrower than one FFT bin and capture nothing; `fix_empty` gives such a filter weight 1 at its nearest bin. |
| `apply_filterbank` | `power_spec`, `H` | np.ndarray | `(T x bins) @ (bins x M) -> T x M` channel energies `E_m[t]`. |
| `log_compress` | `E`, `eps: float = LOG_EPS`, `mode: str = "ln"` | np.ndarray | Compress the energy axis: `ln(E + eps)`, or `10 log10(E + eps)` for `mode="db"`. |

#### Module `asrkit.features.mfcc`

Mel-frequency cepstral coefficients: DCT of log-mel plus delta features.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `dct_matrix` | `n_in: int`, `n_out: int` | np.ndarray | Orthonormal DCT-II basis, shape `(n_out, n_in)`. |
| `mfcc_from_log_mel` | `log_mel`, `n_mfcc: int = 13` | np.ndarray | DCT of each log-mel frame, keeping the first `n_mfcc` coefficients (enough for the envelope, too few for the pitch ripple). |
| `delta` | `feat`, `width: int = 2` | np.ndarray | Regression delta: `sum_n n (c[t+n] - c[t-n]) / (2 sum_n n^2)` with edge padding. |
| `add_deltas` | `mfcc`, `width: int = 2` | np.ndarray | `[c, delta, delta-delta]` -> 39 numbers per frame for 13 MFCCs. |

#### Module `asrkit.features.normalize`

Feature normalisation: per-utterance / global mean-variance, sliding-window CMVN, range scaling.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `mean_variance_normalize` | `feat`, `axis: int = 0`, `eps: float = 1e-8` | np.ndarray | Zero mean / unit variance (`axis=0` -> each channel over time, i.e. per-utterance CMVN). |
| `global_stats` | `list_of_feats` | tuple[np.ndarray, np.ndarray] | Mean and standard deviation over a whole training set -> `(mean, std)`. |
| `apply_global_stats` | `feat`, `mean`, `std`, `eps: float = 1e-8` | np.ndarray | Normalises features with supplied training mean and standard deviation; `eps` guards small standard deviations. |
| `sliding_cmvn` | `feat`, `window: int = 300`, `center: bool = True`, `normalize_variance: bool = True`, `eps: float = 1e-8` | np.ndarray | Mean (and variance) normalisation over a moving window of frames. Suitable for streaming: with `center=False` each frame only uses past frames. |
| `rescale_to_unit_range` | `feat` | np.ndarray | Linear rescaling of the whole array to `[-1, 1]`. |

#### Module `asrkit.features.context`

Frame-context utilities: splicing neighbours, stacking, subsampling.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `splice` | `feat`, `left: int = 4`, `right: int = 4` | np.ndarray | Concatenate each frame with `left` past and `right` future frames (edges replicated). `(T, D) -> (T, D * (left + 1 + right))`; the input of frame-classification networks. |
| `stack_frames` | `feat`, `stack: int = 3`, `stride: int \| None = None` | np.ndarray | Stack `stack` consecutive frames and advance by `stride` (default `stack`). `(T, D) -> (ceil(T / stride), D * stack)`; lowers the frame rate (e.g. 100 -> 33 frames/s). The end is padded by repeating the last frame. |
| `subsample` | `feat`, `factor: int` | np.ndarray | Keep every `factor`-th frame. |

#### Module `asrkit.features.augment`

Feature-level augmentation (SpecAugment-style time and frequency masking).

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `frequency_mask` | `feat`, `max_width: int = 27`, `n_masks: int = 2`, `fill="mean"`, `rng=None` | np.ndarray | Zero out (or mean-fill) up to `n_masks` random bands of up to `max_width` channels. |
| `time_mask` | `feat`, `max_width: int = 100`, `n_masks: int = 2`, `max_ratio: float = 0.2`, `fill="mean"`, `rng=None` | np.ndarray | Mask up to `n_masks` random spans of frames; each span is at most `max_ratio` of the utterance. |
| `spec_augment` | `feat`, `freq_masks: int = 2`, `freq_width: int = 27`, `time_masks: int = 2`, `time_width: int = 100`, `time_max_ratio: float = 0.2`, `fill="mean"`, `rng=None` | np.ndarray | Apply frequency then time masking to a `(T, F)` feature matrix (returns a copy). |

#### Module `asrkit.features.pipeline`

Configurable waveform-to-feature pipeline: optional pre-emphasis, framing, windowing, FFT, power, mel filterbank, logarithmic compression, DCT and optionally delta features.

**Class `FrontEndConfig`** (frozen dataclass): Immutable configuration controlling framing, FFT, mel, MFCC and logarithmic compression. The default frontend yields 80 log-mel channels or 39 MFCC features with deltas.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `sample_rate` | int | `C.DEFAULT_SAMPLE_RATE` | Target waveform sampling rate in Hz (16000). |
| `frame_ms` | float | `C.FRAME_MS` | Frame duration in milliseconds (25). |
| `hop_ms` | float | `C.HOP_MS` | Frame shift in milliseconds (10). |
| `n_fft` | int | `C.N_FFT` | FFT size (512). |
| `window` | str | `"hamming"` | Window name accepted by `get_window`. |
| `preemphasis` | float | `0.0` | Pre-emphasis coefficient; 0 disables it. |
| `n_mels` | int | `C.N_MELS` | Number of mel filters (80). |
| `fmin` | float | `0.0` | Lower mel filter-bank edge in Hz. |
| `fmax` | float \| None | `None` | Upper edge in Hz; `None` means Nyquist. |
| `n_mfcc` | int | `C.N_MFCC` | Number of retained cepstral coefficients (13). |
| `use_deltas` | bool | `True` | Append first- and second-order temporal differences. |
| `log_eps` | float | `C.LOG_EPS` | Small positive constant added before logging (`1e-10`). |
| `log_mode` | str | `"ln"` | `"ln"` for natural log, `"db"` for decibel compression. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `frame_len` | property | int | Frame length in samples, derived from `frame_ms` and `sample_rate`. |
| `hop` | property | int | Hop length in samples, derived from `hop_ms` and `sample_rate`. |
| `n_bins` | property | int | Number of one-sided FFT bins, `n_fft // 2 + 1`. |
| `n_mfcc_total` | property | int | MFCC output width: `n_mfcc * 3` with deltas, `n_mfcc` otherwise. |

**Class `FrontEnd`**: Feature extractor configured by `FrontEndConfig`; keyword overrides replace fields of the supplied or default configuration.

`FrontEnd(config: FrontEndConfig | None = None, **overrides)`.

| Attribute | Type | Description |
|---|---|---|
| `config` | FrontEndConfig | Effective frontend configuration. |
| `filterbank` | np.ndarray | Precomputed mel filterbank of shape `(n_bins, n_mels)`. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `num_frames` | `n_samples: int` | int | Number of complete frames for the given waveform length. |
| `stft` | `x` | np.ndarray | Optionally applies pre-emphasis, frames/windows the waveform and computes a complex one-sided STFT of shape `(T, n_bins)`. |
| `power_spectrogram` | `x` | np.ndarray | Squared magnitude of the STFT, shape `(T, n_bins)`. |
| `spectrogram_db` | `x` | np.ndarray | Power spectrogram converted to dB, shape `(T, n_bins)`. |
| `mel_energies` | `x` | np.ndarray | Projects the power spectrogram through the cached mel filterbank, shape `(T, n_mels)`. |
| `log_mel` | `x` | np.ndarray | Log-compresses mel energies using configured epsilon and mode; shape `(T, n_mels)`. |
| `mfcc` | `x` | np.ndarray | DCT of log-mel features, optionally concatenated with delta and delta-delta features; shape `(T, n_mfcc_total)`. |
| `__call__` | `x`, `kind: str = "log_mel"` | np.ndarray | Dispatches to `"log_mel"`, `"mfcc"`, `"spectrogram"` (dB), `"stft"` or `"mel_energies"`; raises `ValueError` for another kind. |
| `extractor` | `kind: str = "log_mel"` | Callable[[np.ndarray], np.ndarray] | A plain `waveform -> features` callable (handy for datasets and data loaders). |
| `from_file` | `path`, `kind: str = "log_mel"`, `offset: float = 0.0`, `duration: float \| None = None` | np.ndarray | Load an audio file (mono, resampled to `config.sample_rate`) and extract features. |

---

### Sub-package `asrkit.text`

Text normalization, tokenization, n-gram language models, decoder task/timestamp tokens and transcript-quality filtering.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `LanguageModel`, `NgramLM`, `START`, `END`, `TRANSCRIBE`, `TRANSLATE`, `NO_TIMESTAMPS`, `NO_SPEECH`, `language_token`, `time_token`, `parse_time_token`, `build_task_prefix`, `ParsedSequence`, `parse_task_sequence`, `times_to_tokens`, `tokens_to_segments`, `machine_transcript_signals`, `looks_machine_generated`, `normalize_for_match`, `shingles`, `jaccard`, `find_near_duplicates`, `deduplicate`, `find_contaminated`, `normalize_text`, `strip_diacritics`, `normalize_arabic`, `remove_punctuation`, `Tokenizer`, `CharTokenizer`, `WordTokenizer`, `BLANK`, `PAD`, `UNK`, `BOS`, `EOS`. |

#### Module `asrkit.text.normalize`

Transcript normalisation applied before training and scoring.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `strip_diacritics` | `text: str` | str | Remove combining marks (accents, Arabic harakat/tashkeel, ...) and the Arabic tatweel. |
| `normalize_arabic` | `text: str` | str | Unify common Arabic letter variants (alef forms, alef maqsura, ta marbuta) and drop tatweel. |
| `remove_punctuation` | `text: str`, `keep: str = "'"` | str | Replace punctuation and symbols with spaces, except the characters in `keep`. |
| `normalize_text` | `text: str`, `lowercase: bool = True`, `punctuation: bool = True`, `keep: str = "'"`, `unicode_form: str \| None = "NFKC"`, `diacritics: bool = False`, `arabic: bool = False`, `collapse_whitespace: bool = True` | str | Clean a transcript. Parameter details: lowercase : fold to lower case. punctuation : strip punctuation/symbols (characters in `keep` survive). unicode_form : Unicode normalisation form (`None` to skip). diacritics : strip combining marks (accents, Arabic harakat). arabic : unify Arabic letter variants. collapse_whitespace : squeeze runs of whitespace and trim. |

#### Module `asrkit.text.tokenizer`

Vocabularies and tokenizers mapping text to integer ids and back (character- and word-level).

| Global variable | Type | Description |
|---|---|---|
| `BLANK` | str | `"<blank>"`: CTC blank, id 0 when requested by a builder. |
| `PAD` | str | `"<pad>"`: padding symbol. |
| `UNK` | str | `"<unk>"`: unknown token. |
| `BOS` | str | `"<s>"`: beginning-of-sequence marker. |
| `EOS` | str | `"</s>"`: end-of-sequence marker. |

**Class `Tokenizer`**: Base vocabulary and encode/decode machinery; subclasses supply split/join behavior.

`Tokenizer(tokens: Sequence[str])`.

| Attribute | Type | Description |
|---|---|---|
| `tokens` | list[str] | Unique tokens in id order. |
| `kind` | str | Class-level tokenizer identifier (`"base"`). |
| `blank_id` | property, int or None | Id of `<blank>`, if present. |
| `pad_id` | property, int or None | Id of `<pad>`, if present. |
| `unk_id` | property, int or None | Id of `<unk>`, if present. |
| `bos_id` | property, int or None | Id of `<s>`, if present. |
| `eos_id` | property, int or None | Id of `</s>`, if present. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `__len__` | none | int | Vocabulary size, including selected special tokens. |
| `__contains__` | `token: str` | bool | Whether a token occurs in the vocabulary. |
| `token_to_id` | `token: str` | int | Looks up a token, falling back to `<unk>` when present; raises `KeyError` for unknown tokens without an unknown id. |
| `id_to_token` | `i: int` | str | Returns the vocabulary token at index `i`. |
| `split` | `text: str` | list[str] | Subclass hook: splits text into tokens; base implementation raises `NotImplementedError`. |
| `join` | `tokens: Sequence[str]` | str | Subclass hook: joins tokens into text; base implementation raises `NotImplementedError`. |
| `encode` | `text: str`, `add_bos: bool = False`, `add_eos: bool = False` | list[int] | Splits text and maps tokens to ids, optionally prepending BOS and appending EOS (the special tokens must exist). |
| `decode` | `ids: Iterable[int]`, `skip_special: bool = True` | str | Maps ids to tokens, optionally removes special tokens, then joins using the subclass. |
| `save` | `path` | None | Writes a UTF-8 JSON file with tokenizer type, ordered tokens and subtype configuration. |
| `load` | `path` (staticmethod) | Tokenizer | Reads tokenizer JSON and reconstructs the saved character or word tokenizer. |

**Class `CharTokenizer(Tokenizer)`**: Character-level tokenizer, replacing spaces with a configurable token (`"|"` by default).

`CharTokenizer(tokens: Sequence[str], space_token: str = "|")`.

Inherits vocabulary, special-token properties, encoding, decoding, and persistence methods from `Tokenizer`.

| Attribute | Type | Description |
|---|---|---|
| `kind` | str | Class-level tokenizer identifier (`"char"`). |
| `space_token` | str | Character used to represent spaces. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `build` | `texts: Iterable[str]`, `blank: bool = True`, `pad: bool = False`, `unk: bool = True`, `bos_eos: bool = False`, `space_token: str = "\|"`, `min_count: int = 1` (classmethod) | CharTokenizer | Collect the characters of a corpus (most frequent first), after the special tokens. |
| `split` | `text: str` | list[str] | Replaces spaces by `space_token` and splits into individual characters. |
| `join` | `tokens: Sequence[str]` | str | Concatenates tokens, restores spaces and strips surrounding whitespace. |

**Class `WordTokenizer(Tokenizer)`**: Whitespace-separated word tokenizer.

`WordTokenizer(tokens: Sequence[str])`. Inherits the vocabulary constructor and methods of `Tokenizer`.

| Attribute | Type | Description |
|---|---|---|
| `kind` | str | Class-level tokenizer identifier (`"word"`). |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `build` | `texts: Iterable[str]`, `max_size: int \| None = None`, `min_count: int = 1`, `blank: bool = False`, `pad: bool = True`, `unk: bool = True`, `bos_eos: bool = True` (classmethod) | WordTokenizer | Counts whitespace-separated words, filters by minimum count, orders by descending count then lexical order, truncates to `max_size` ordinary words and prepends selected special tokens. |
| `split` | `text: str` | list[str] | Splits on whitespace. |
| `join` | `tokens: Sequence[str]` | str | Joins tokens with one space. |

#### Module `asrkit.text.lm`

A small n-gram language model, trained on token sequences only (no audio).

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `LanguageModel`, `NgramLM`. |

**Class `LanguageModel`** (Protocol): Runtime-checkable protocol for a language model used in decoding.

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `log_prob` | `history: Sequence[int]`, `token: int` | float | `log P(token \| history)` (natural log). |
| `end_log_prob` | `history: Sequence[int]` | float | `log P(end of sequence \| history)`. |

**Class `NgramLM`**: Interpolated absolute-discounting n-gram language model over integer token ids, with add-k unigram smoothing and a separate end symbol.

`NgramLM(vocab_size: int, order: int = 3, discount: float = 0.75, add_k: float = 0.1)`.

Uses token ids in `[0, vocab_size)` and learns from text token sequences; an extra end symbol is modeled internally.

| Attribute | Type | Description |
|---|---|---|
| `vocab_size` | int | Number of token ids (at least 1). |
| `order` | int | Maximum n-gram order (at least 1). |
| `discount` | float | Absolute discount, strictly between 0 and 1. |
| `add_k` | float | Positive unigram additive smoothing constant. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `fit` | `sequences: Iterable[Sequence[int]]` | NgramLM | Count n-grams of every sequence (with start padding and an end symbol). Returns `self`. |
| `log_prob` | `history: Sequence[int]`, `token: int` | float | `log P(token \| history)`. |
| `end_log_prob` | `history: Sequence[int]` | float | `log P(end \| history)`. |
| `sequence_log_prob` | `sequence: Sequence[int]`, `end: bool = True` | float | `log P(sequence)` (with the end symbol unless `end=False`). |
| `perplexity` | `sequences: Iterable[Sequence[int]]` | float | Per-token perplexity (the end symbol counts as a token). |

#### Module `asrkit.text.multitask`

Multi-task decoder control and timestamp tokens, using token strings rather than integer ids.

| Global variable | Type | Description |
|---|---|---|
| `START` | str | `"<\|startoftranscript\|>"`: start of transcript prompt. |
| `END` | str | `"<\|endoftext\|>"`: end of generated sequence. |
| `TRANSCRIBE` | str | `"<\|transcribe\|>"`: transcription task token. |
| `TRANSLATE` | str | `"<\|translate\|>"`: translation task token. |
| `NO_TIMESTAMPS` | str | `"<\|notimestamps\|>"`: disable timestamp generation. |
| `NO_SPEECH` | str | `"<\|nospeech\|>"`: no speech detected. |
| `__all__` | list[str] | Public names: `START`, `END`, `TRANSCRIBE`, `TRANSLATE`, `NO_TIMESTAMPS`, `NO_SPEECH`, `language_token`, `time_token`, `parse_time_token`, `build_task_prefix`, `ParsedSequence`, `parse_task_sequence`, `times_to_tokens`, `tokens_to_segments`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `language_token` | `code: str` | str | `"ar" -> "<\|ar\|>"`. |
| `time_token` | `seconds: float`, `resolution: float = 0.02` | str | Quantise a time to the nearest `resolution` and write it as `"<\|1.24\|>"`. |
| `parse_time_token` | `token: str` | float \| None | `"<\|1.24\|>" -> 1.24`; `None` if `token` is not a time token. |
| `build_task_prefix` | `language: str \| None = None`, `task: str = "transcribe"`, `timestamps: bool = False` | list[str] | Start sequence that asks for a task. `language=None` leaves the language token out so the model must predict it (language identification with no separate model). `task` is `"transcribe"` or `"translate"`. |
| `parse_task_sequence` | `tokens: Sequence[str]` | ParsedSequence | Read control tokens off a token-string sequence; everything else is text. |
| `times_to_tokens` | `segments: Sequence[tuple]`, `resolution: float = 0.02` | list[str] | `[(start, end, text), ...]` -> `<\|start\|> text <\|end\|>` for every segment. |
| `tokens_to_segments` | `tokens: Sequence[str]` | list[tuple] | Inverse of `times_to_tokens`: `[(start, end, text), ...]`. A segment still open at the end (no closing time token) is dropped. |

**Class `ParsedSequence`** (dataclass): Control information and remaining tokens extracted from a generated task sequence.

`ParsedSequence(language, task, timestamps, no_speech, text_tokens)`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `language` | str \| None | `None` | Detected or prompted language code, if present. |
| `task` | str \| None | `None` | `"transcribe"`, `"translate"` or `None`. |
| `timestamps` | bool | `True` | Whether timestamps are enabled. |
| `no_speech` | bool | `False` | Whether no-speech token is present. |
| `text_tokens` | list | `list()` | Remaining generated token strings. |

#### Module `asrkit.text.quality`

Heuristics for machine-generated transcripts, approximate duplication and overlaps between training/evaluation transcripts.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `machine_transcript_signals`, `looks_machine_generated`, `normalize_for_match`, `shingles`, `jaccard`, `find_near_duplicates`, `deduplicate`, `find_contaminated`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `machine_transcript_signals` | `text: str` | dict | Surface signals of machine-written text (each `True` is evidence, none is proof). Keys: `n_words`, `no_comma`, `no_question_mark`, `no_sentence_punctuation`, `single_case` (all cased letters upper or all lower; scripts without case never trigger it), `no_punctuation` (not one punctuation mark). |
| `looks_machine_generated` | `text: str`, `min_words: int = 20` | bool | Heuristic: single-case text, or long text with no punctuation at all, or long text that has neither a comma nor a question mark nor a sentence end. Short texts are only judged on letter case. `min_words` is the length from which missing punctuation counts as evidence. |
| `normalize_for_match` | `text: str` | str | Casefold, drop punctuation, collapse whitespace: the form used to compare transcripts. |
| `shingles` | `text: str`, `n: int = 3` | set | Set of word `n`-grams of the normalised text (the whole text if it has fewer than `n` words). |
| `jaccard` | `a: set`, `b: set` | float | `\|a & b\| / \|a \| b\|` (0 for two empty sets). |
| `find_near_duplicates` | `texts: Sequence[str]`, `threshold: float = 0.8`, `n: int = 3` | list[tuple] | Index pairs `(i, j)`, `i < j`, whose shingle Jaccard similarity is `>= threshold`. An inverted index over shingles means only texts that share at least one shingle are compared. |
| `deduplicate` | `texts: Sequence[str]`, `threshold: float = 0.8`, `n: int = 3` | list[int] | Indices to keep: the first of every group of (near-)identical transcripts. |
| `find_contaminated` | `train_texts: Sequence[str]`, `eval_texts: Iterable[str]`, `threshold: float = 0.8`, `n: int = 3` | list[int] | Indices of training transcripts that (nearly) repeat an evaluation transcript. Removing them keeps a benchmark a test set, so scores on it stay zero-shot. |

---

### Sub-package `asrkit.data`

Utterance manifests, on-demand audio datasets, feature/target padding, batching and weak-supervision filtering.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `FilterReport`, `filter_weak_pairs`, `Utterance`, `read_manifest`, `write_manifest`, `read_kaldi_dir`, `write_kaldi_dir`, `fill_durations`, `filter_by_duration`, `Sample`, `Batch`, `SpeechDataset`, `pad_sequences`, `collate`, `batch_iterator`. |

#### Module `asrkit.data.manifest`

Utterance manifests: JSON-lines and Kaldi-style data directories.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `read_manifest` | `path`, `root: str \| Path \| None = None` | list[Utterance] | Read a JSON-lines manifest (one object per line). Recognised keys: `id`, one of `audio_filepath`/`audio_path`/`audio`/`path`/`wav`, `text`, `duration`, `speaker`. Other keys go to `Utterance.extra`. Relative audio paths are resolved against `root` (default: the manifest's folder). |
| `write_manifest` | `path`, `utterances: Iterable[Utterance]` | None | Write a JSON-lines manifest. |
| `read_kaldi_dir` | `directory` | list[Utterance] | Read a Kaldi-style data directory: `wav.scp` (`id path`), `text` (`id words...`), optional `utt2spk`. Pipe commands in `wav.scp` are not supported. |
| `write_kaldi_dir` | `directory`, `utterances: Iterable[Utterance]` | None | Writes a Kaldi-style directory, sorted by utterance id, with `wav.scp`, `text` and `utt2spk` when any speaker is supplied. |
| `fill_durations` | `utterances: Iterable[Utterance]`, `overwrite: bool = False` | list[Utterance] | Fill in missing durations by reading audio headers. |
| `filter_by_duration` | `utterances: Iterable[Utterance]`, `min_s: float = 0.0`, `max_s: float = float("inf")` | list[Utterance] | Keep utterances whose (known) duration lies in `[min_s, max_s]`. |

**Class `Utterance`** (dataclass): One manifest entry describing an audio file and its transcript plus optional metadata.

`Utterance(id, audio_path, text, duration, speaker, extra)`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `id` | str | required | Utterance identifier. |
| `audio_path` | str | required | Audio file path. |
| `text` | str | `""` | Transcript. |
| `duration` | float \| None | `None` | Audio duration in seconds; `None` if unknown. |
| `speaker` | str \| None | `None` | Optional speaker identifier. |
| `extra` | dict | `dict()` | Additional manifest metadata; new dictionary per instance. |

#### Module `asrkit.data.dataset`

Datasets and batching, framework-agnostic (plain NumPy; wrap in any deep-learning loader).

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `pad_sequences` | `seqs: Sequence[np.ndarray]`, `pad_value: float = 0.0`, `dtype=None` | tuple[np.ndarray, np.ndarray] | Right-pad arrays that differ only in their first axis -> `(padded (B, L_max, ...), lengths (B,))`. |
| `collate` | `samples: Sequence[Sample]`, `feature_pad: float = 0.0`, `target_pad: int = 0` | Batch | Pad a list of samples into one `Batch`. |
| `batch_iterator` | `dataset: SpeechDataset`, `batch_size: int`, `shuffle: bool = False`, `bucket_by_duration: bool = False`, `drop_last: bool = False`, `seed: int \| None = 0`, `feature_pad: float = 0.0`, `target_pad: int = 0` | Iterator[Batch] | Yield padded batches. `bucket_by_duration` groups similar-length utterances (needs `Utterance.duration`) to cut padding; with `shuffle` the order of the buckets (and, otherwise, of all utterances) is randomised. |

**Class `Sample`** (dataclass): One extracted utterance with its feature matrix, optional encoded targets and text.

`Sample(id, features, targets, text)`.

| Attribute | Type | Description |
|---|---|---|
| `id` | str | Utterance identifier. |
| `features` | np.ndarray | Feature matrix `(T, D)`. |
| `targets` | list[int] \| None | Token ids, or `None` when no tokenizer is configured. |
| `text` | str | Transcript after optional text normalization. |

**Class `Batch`** (dataclass): Batch of padded feature matrices and (when available) padded target sequences, with their original lengths.

`Batch(ids, features, feature_lengths, targets, target_lengths, texts)`.

| Attribute | Type | Description |
|---|---|---|
| `ids` | list[str] | Utterance ids in batch order. |
| `features` | np.ndarray | Padded feature tensor `(B, T_max, D)`. |
| `feature_lengths` | np.ndarray | Original feature-frame counts `(B,)`. |
| `targets` | np.ndarray \| None | Padded ids `(B, L_max)`, or `None` if samples do not all have targets. |
| `target_lengths` | np.ndarray \| None | Original target lengths `(B,)`, or `None`. |
| `texts` | list[str] | Transcripts in batch order. |

**Class `SpeechDataset`**: Indexable dataset that reads each utterance on demand, resamples audio, applies optional augmentation, extracts features and tokenizes text.

`SpeechDataset(utterances: Sequence[Utterance], feature_fn: Callable[[np.ndarray], np.ndarray], sample_rate: int = 16000, tokenizer=None, text_fn: Callable[[str], str] | None = None, wave_augment: Callable[[np.ndarray], np.ndarray] | None = None, feature_augment: Callable[[np.ndarray], np.ndarray] | None = None)`.

| Attribute | Type | Description |
|---|---|---|
| `utterances` | list[Utterance] | List of manifest entries. |
| `feature_fn` | Callable[[np.ndarray], np.ndarray] | Feature extractor applied to each waveform. |
| `sample_rate` | int | Rate to which loaded mono audio is resampled. |
| `tokenizer` | Tokenizer or None | Optional tokenizer exposing `encode`. |
| `text_fn` | Callable[[str], str] or None | Optional transcript normalization function. |
| `wave_augment` | Callable[[np.ndarray], np.ndarray] or None | Optional waveform transform before feature extraction. |
| `feature_augment` | Callable[[np.ndarray], np.ndarray] or None | Optional feature transform after extraction. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `__len__` | none | int | Number of utterances. |
| `__getitem__` | `i: int` | Sample | Loads and processes utterance at index `i`, returning one `Sample`. |
| `__iter__` | none | Iterator[Sample] | Yields samples in manifest order. |

#### Module `asrkit.data.filtering`

Filtering weakly supervised (audio, transcript) pairs.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `FilterReport`, `filter_weak_pairs`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `filter_weak_pairs` | `utterances: Iterable[Utterance]`, `*`, `machine_filter: bool = True`, `min_words: int = 20`, `spoken_language_fn: Callable[[Utterance], str] \| None = None`, `expected_language: str \| None = None`, `dedupe_threshold: float \| None = 0.8`, `eval_texts: Sequence[str] \| None = None`, `contamination_threshold: float = 0.8`, `min_chars: int = 1` | FilterReport | Apply the filters in order and report why each rejected pair was dropped. Order and reasons: `"empty"` (fewer than `min_chars` characters), `"machine_generated"`, `"language_mismatch"` (`spoken_language_fn(utt)` differs from the language the transcript claims: `expected_language` or `utt.extra["language"]`), `"contaminated"` (overlaps `eval_texts`), `"duplicate"` (near-identical to an earlier kept transcript; skipped when `dedupe_threshold` is `None`). |

**Class `FilterReport`** (dataclass): Result of `filter_weak_pairs`: kept pairs and, per reason, the pairs that were dropped.

`FilterReport(kept, rejected)`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `kept` | list | required | Utterances retained after filtering. |
| `rejected` | dict | `dict()` | Mapping from rejection reason to lists of discarded utterances. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `n_rejected` | property | int | Sum of the numbers of utterances in every rejection category. |
| `keep_fraction` | property | float | Kept count divided by total kept plus rejected; zero for an empty report. |

---

### Sub-package `asrkit.hmm`

Hidden Markov model parameters, left-to-right topology, log-domain forward/backward and Viterbi, forced alignment, discrete-model training and small reference algorithms.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `HMM`, `left_to_right_transitions`, `left_to_right_start`, `uniform_alignment`, `alignment_to_segments`, `forward`, `backward`, `forward_backward`, `ForwardResult`, `Posteriors`, `final_mask`, `viterbi`, `backtrace`, `path_log_prob`, `ViterbiResult`, `count_alignments`, `enumerate_alignments`, `enumerate_all_paths`, `brute_force`, `forward_linear`, `viterbi_linear`, `ChainState`, `phones_to_chain`, `forced_align`, `ForcedAlignment`, `PhoneSegment`, `DiscreteHMM`, `format_trellis`. |

#### Module `asrkit.hmm.model`

Defines HMM probability arrays and discrete observation encoding. Framework-independent algorithms consume the resulting `(T, N)` observation log-score matrix rather than requiring a particular emissions model.

**Class `HMM`** (dataclass): HMM parameters in the probability domain, optionally with a discrete emission table and named states/symbols.

`HMM(pi, A, B, states, symbols)`.

Converts probability arrays to floating point and calls `validate()` during construction. Use a discrete emission table for symbol encoding and sampling.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `pi` | np.ndarray | required | Initial state probabilities `(N,)`. |
| `A` | np.ndarray | required | Transition probabilities `(N, N)`, each row sums to 1. |
| `B` | np.ndarray \| None | `None` | Optional discrete emission probabilities `(N, V)`, each row sums to 1. |
| `states` | list[str] \| None | `None` | Optional state-name list. |
| `symbols` | list[str] \| None | `None` | Optional observation-symbol list. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `validate` | `atol: float = 1e-8` | None | Checks transition matrix shape, start-probability sum, transition row sums and (if supplied) emission matrix row count and row sums; invalid values raise `ValueError`. |
| `n_states` | property | int | Number of states (`len(pi)`). |
| `n_symbols` | property | int | Emission vocabulary size, or 0 without a discrete emission table. |
| `log_pi` | property | np.ndarray | Log of the initial-state probabilities, including negative infinity for zero entries. |
| `log_A` | property | np.ndarray | Log transition matrix. |
| `log_B` | property | np.ndarray | Log discrete emission table; raises `ValueError` when `B` is absent. |
| `state_index` | `name` | int | Looks up a state name in `states` or converts a supplied numeric state to an integer. |
| `encode` | `obs: Sequence` | np.ndarray | Map symbols (`'h'`, `'v'`, ...) to integer column indices of `B`. |
| `log_obs` | `obs: Sequence` | np.ndarray | `(T, N)` matrix of `log b_j(x_t)` for a discrete sequence. |
| `sample` | `n_frames: int`, `rng=None` | tuple[np.ndarray, list] | Samples an initial state and subsequent transitions and emissions; returns state indices and a list of observation symbols (or integer ids when no names are configured). Requires `B`. |
| `joint_log_prob` | `path: Sequence[int]`, `obs: Sequence` | float | `log P(X, Q \| lambda)` for one state sequence `Q`. |

#### Module `asrkit.hmm.topology`

Left-to-right HMM topology and alignment utilities.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `left_to_right_transitions` | `n_states: int`, `self_loop: float = 0.5` | np.ndarray | Each state either stays (`self_loop`) or moves on; the last state stays forever. |
| `left_to_right_start` | `n_states: int` | np.ndarray | A word cannot start in the middle: pi = (1, 0, ..., 0). |
| `uniform_alignment` | `n_frames: int`, `n_states: int` | np.ndarray | Flat start: split frames evenly among states (6 frames, 2 states -> 000111). |
| `alignment_to_segments` | `path` | list[tuple[int, int, int]] | Run-length encode a state path -> `[(state, start, end_exclusive), ...]`. |

#### Module `asrkit.hmm.forward_backward`

Log-domain evaluation and posterior computations. `log_pi`, `log_A`, and `log_obs` have shapes `(N,)`, `(N, N)`, and `(T, N)`; `final_states=None` permits any ending.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `final_mask` | `n_states: int`, `final_states=None` | np.ndarray | Boolean vector of length `n_states` selecting permitted terminal states; accepts an index, index sequence, compatible Boolean mask or `None` for every state. |
| `forward` | `log_pi`, `log_A`, `log_obs`, `final_states=None` | ForwardResult | alpha_1(j) = pi_j b_j(x_1); alpha_t(j) = [sum_i alpha_{t-1}(i) a_ij] b_j(x_t). Many alignments share the same beginning, so each partial sum is computed once and reused: O(N^2 T) instead of listing every alignment. |
| `backward` | `log_A`, `log_obs`, `final_states=None` | np.ndarray | beta_t(i) = sum_j a_ij b_j(x_{t+1}) beta_{t+1}(j), beta_T = 1 on the final states. |
| `forward_backward` | `log_pi`, `log_A`, `log_obs`, `final_states=None` | Posteriors | Soft state shares `gamma` and expected transition counts `xi` (the E-step of Baum-Welch). |

**Class `ForwardResult`** (dataclass): Log-domain forward trellis and total sequence log-likelihood.

`ForwardResult(log_alpha, log_likelihood)`.

| Attribute | Type | Description |
|---|---|---|
| `log_alpha` | np.ndarray | Log-domain forward trellis `(T, N)`. |
| `log_likelihood` | float | Total sequence log-probability over allowed endings. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `alpha` | property | np.ndarray | Probability-domain forward trellis (`exp(log_alpha)`). |
| `likelihood` | property | float | Exponentiated total sequence log-likelihood. |

**Class `Posteriors`** (dataclass): State posterior probabilities, aggregate transition posteriors and sequence log-likelihood.

`Posteriors(gamma, xi_sum, log_likelihood)`.

| Attribute | Type | Description |
|---|---|---|
| `gamma` | np.ndarray | State posterior probability matrix `(T, N)`. |
| `xi_sum` | np.ndarray | Expected total count of each state transition `(N, N)`. |
| `log_likelihood` | float | Total sequence log-likelihood. |

#### Module `asrkit.hmm.viterbi`

Decoding: the single best state sequence (Viterbi).

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `backtrace` | `psi`, `last_state: int` | np.ndarray | q*_t = psi_{t+1}(q*_{t+1}) for t = T-1, ..., 1 (psi is indexed by the *later* frame). |
| `viterbi` | `log_pi`, `log_A`, `log_obs`, `final_states=None` | ViterbiResult | delta_t(j) = max_i [delta_{t-1}(i) a_ij] b_j(x_t); psi_t(j) = argmax_i ... Used for decoding (which words) and for forced alignment (which frames belong to which phone). |
| `path_log_prob` | `path`, `log_pi`, `log_A`, `log_obs` | float | `log P(X, Q \| lambda) = log pi_q1 b_q1(x1) + sum_t [log a_{q_{t-1} q_t} + log b_{q_t}(x_t)]`. |

**Class `ViterbiResult`** (dataclass): Log-domain best-path trellis, predecessor indices, decoded path and best path score.

`ViterbiResult(log_delta, psi, path, log_prob)`.

| Attribute | Type | Description |
|---|---|---|
| `log_delta` | np.ndarray | Log-domain best-path scores `(T, N)`. |
| `psi` | np.ndarray | Predecessor index for each trellis cell `(T, N)`. |
| `path` | np.ndarray | Best state sequence `(T,)`. |
| `log_prob` | float | Log-probability of best complete alignment. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `prob` | property | float | Exponentiated best-path log-probability. |
| `delta` | property | np.ndarray | Probability-domain Viterbi trellis (`exp(log_delta)`). |

#### Module `asrkit.hmm.alignment`

Forced alignment: when the transcript is known, Viterbi tells where each phone is.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `phones_to_chain` | `phones: Sequence[str]`, `states_per_phone: int = 3` | list[ChainState] | Expand a phone sequence into the left-to-right chain of HMM states. |
| `forced_align` | `log_state_scores`, `chain: Sequence[ChainState]`, `state_columns: Sequence[int]`, `self_loop: float = 0.5` | ForcedAlignment | Align frames to a known phone chain. `log_state_scores` is `(T, S)` - the acoustic score of every *distinct* acoustic state for every frame (from a GMM bank or a neural network). `state_columns[i]` is the column of that matrix used by chain position `i` (so repeated phones share parameters). |

**Class `ChainState`** (frozen dataclass): State in the forced-alignment chain; repeated phones are identified by their sentence position.

`ChainState(phone_index, phone, substate)`.

| Attribute | Type | Description |
|---|---|---|
| `phone_index` | int | Phone position in the transcript (distinguishes repeated phones). |
| `phone` | str | Phone symbol. |
| `substate` | int | Index within that phone's chain of states. |

**Class `PhoneSegment`** (dataclass): Phone interval with inclusive start and exclusive end frame.

`PhoneSegment(phone, start, end)`.

| Attribute | Type | Description |
|---|---|---|
| `phone` | str | Phone symbol. |
| `start` | int | First frame (inclusive). |
| `end` | int | Frame after the final frame (exclusive). |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `n_frames` | property | int | Length in frames (`end - start`). |

**Class `ForcedAlignment`** (dataclass): Result of Viterbi forced alignment over a pronunciation-state chain.

`ForcedAlignment(chain_path, frame_phones, segments, log_prob)`.

| Attribute | Type | Description |
|---|---|---|
| `chain_path` | np.ndarray | Best chain-state index per frame `(T,)`. |
| `frame_phones` | list[str] | Phone label per frame. |
| `segments` | list[PhoneSegment] | Phone segments in transcript order. |
| `log_prob` | float | Best alignment log-probability. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `times` | `hop_s: float` | list[tuple[str, float, float]] | Segments as `(phone, start_seconds, end_seconds)`. |

#### Module `asrkit.hmm.discrete`

Discrete-observation HMM exposing the three classic problems:

**Class `DiscreteHMM`**: Wrapper around a discrete-emission HMM providing forward scoring, Viterbi decoding and Baum–Welch training.

`DiscreteHMM(hmm: HMM, final_states=None)`.

| Attribute | Type | Description |
|---|---|---|
| `hmm` | HMM | Underlying probability-domain HMM with a discrete emission table. |
| `final_states` | int or sequence or None | Permitted final states used during forward/Viterbi scoring and training. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `score` | `obs: Sequence` | float | log P(X \| lambda): the TOTAL over all alignments. |
| `decode` | `obs: Sequence` | ViterbiResult | Runs Viterbi over the HMM's discrete emission scores and configured final states. |
| `viterbi_score` | `obs: Sequence` | float | log P*: the BEST single alignment only. |
| `fit` | `sequences: Sequence[Sequence]`, `n_iter: int = 20`, `tol: float = 1e-8`, `update_pi: bool = True` | list[float] | Baum-Welch. Zeros in pi/A/B stay zero (so left-to-right structure is preserved). Returns the total log-likelihood after each iteration (non-decreasing). |
| `random_left_to_right` | `n_states: int`, `n_symbols: int`, `seed: int = 0`, `symbols=None` (classmethod) | DiscreteHMM | A left-to-right word model with random emissions (a starting point for training). |

#### Module `asrkit.hmm.reference`

Slow, obviously-correct reference implementations used to validate the fast algorithms (exhaustive enumeration of alignments, probability-domain trellises).

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `count_alignments` | `n_frames: int`, `n_states: int` | int | Left-to-right alignments: choose `N-1` switch points among `T-1` gaps. Grows astronomically: T=300, N=120 -> ~9e85. |
| `enumerate_alignments` | `n_frames: int`, `n_states: int` | Iterator[np.ndarray] | Yield every left-to-right alignment (start in state 0, end in the last state). |
| `enumerate_all_paths` | `n_frames: int`, `n_states: int` | Iterator[np.ndarray] | Yield all `N^T` state sequences (for tiny problems). |
| `brute_force` | `log_pi`, `log_A`, `log_obs`, `final_states=None`, `paths: str = "all"` | tuple[float, np.ndarray or None, float, int] | List alignments one by one -> `(total_log_prob, best_path, best_log_prob, n_nonzero)`. `paths="all"` enumerates every state sequence, `"left_to_right"` only the monotone ones. |
| `forward_linear` | `pi`, `A`, `obs_prob`, `final_states=None` | np.ndarray | Computes the probability-domain forward trellis `(T, N)`; unlike the log-domain implementation, this reference can underflow. The `final_states` parameter is present but not used to modify the returned trellis. |
| `viterbi_linear` | `pi`, `A`, `obs_prob` | tuple[np.ndarray, np.ndarray] | Probability-domain Viterbi trellis -> `(delta, psi)`. |

#### Module `asrkit.hmm.display`

Formats a numeric trellis as a human-readable aligned text table.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `format_trellis` | `table`, `state_names=None`, `obs=None`, `fmt: str = "{:.4g}"`, `title: str = ""` | str | `table` is `(T, N)` in the *probability* domain (use `np.exp` on log tables). |

---

### Sub-package `asrkit.gmm`

Gaussian density scoring, k-means clustering and diagonal-covariance mixtures with expectation-maximization fitting.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `z_score`, `gaussian_pdf`, `gaussian_logpdf`, `peak_height`, `diag_gaussian_logpdf`, `kmeans`, `kmeans_plus_plus_init`, `KMeansResult`, `DiagonalGMM`. |

#### Module `asrkit.gmm.gaussian`

Gaussian densities. A density scores a point; it is not a probability and can exceed 1.

| Global variable | Type | Description |
|---|---|---|
| `SQRT_2PI` | np.float64 | `sqrt(2π)`: common Gaussian normalization factor. |
| `LOG_SQRT_2PI` | np.float64 | `0.5 * log(2π)`: log of the Gaussian normalization factor. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `z_score` | `x`, `mu`, `sigma` | float or np.ndarray | How many sigma-widths x is from the centre: `z = (x - mu) / sigma`. |
| `gaussian_pdf` | `x`, `mu`, `sigma` | float or np.ndarray | `N(x; mu, sigma) = exp(-z^2/2) / (sqrt(2 pi) sigma)`. The peak height is `0.4 / sigma`, so the density can exceed 1 (sigma = 0.1 -> ~4). |
| `gaussian_logpdf` | `x`, `mu`, `sigma` | float or np.ndarray | `log N = -log(sqrt(2 pi) sigma) - z^2 / 2`. |
| `peak_height` | `sigma` | float or np.ndarray | Height at the centre: `1 / (sqrt(2 pi) sigma)` ~ `0.4 / sigma`. |
| `diag_gaussian_logpdf` | `X`, `mean`, `var` | np.ndarray | Diagonal-covariance D-dim Gaussian: a product of D one-dimensional Gaussians. `X` is `(T, D)`; `mean`/`var` are `(D,)` -> `(T,)` log-densities. A 39-D bump therefore has 39 means and 39 variances. |

#### Module `asrkit.gmm.kmeans`

k-means clustering (the hard-assignment version of EM).

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `kmeans_plus_plus_init` | `X`, `k: int`, `rng=None` | np.ndarray | Spread-out starting centres. |
| `kmeans` | `X`, `init_centers`, `max_iter: int = 100` | KMeansResult | Repeat until nobody switches: 1. Assign: every point joins the nearer centre. 2. Update: each centre walks to the average of its group. |

**Class `KMeansResult`** (dataclass): Final cluster centers, assignments and iteration history of k-means.

`KMeansResult(centers, labels, history, n_iter)`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `centers` | np.ndarray | required | Cluster centers `(K, D)`. |
| `labels` | np.ndarray | required | Assigned cluster id per observation `(N,)`. |
| `history` | list | `list()` | Pairs of center and label arrays from each iteration. |
| `n_iter` | int | `0` | Number of iterations. |

#### Module `asrkit.gmm.gmm`

Diagonal-covariance Gaussian mixture scoring and expectation-maximization training. E-step estimates component responsibilities, M-step re-estimates weighted means, variances and mixture weights.

**Class `DiagonalGMM`**: Trainable diagonal-covariance Gaussian mixture model; mixture weights must sum to one.

`DiagonalGMM(weights, means, variances, var_floor: float = 1e-3)`.

| Attribute | Type | Description |
|---|---|---|
| `weights` | np.ndarray | Component probabilities `(M,)`, summing to 1. |
| `means` | np.ndarray | Component means `(M, D)`. |
| `variances` | np.ndarray | Component diagonal variances `(M, D)`. |
| `var_floor` | float | Minimum variance applied during M-step and initialization. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `n_components` | property | int | Number of mixture components (length of `weights`). |
| `n_features` | property | int | Dimensionality of each component mean. |
| `component_log_prob` | `X` | np.ndarray | `(T, M)` matrix of `log c_m + log N(x_t; mu_m, var_m)`. |
| `log_prob` | `X` | np.ndarray | `log p(x_t)` per frame - this is `log b_j(x_t)` when used as an HMM emission. |
| `score` | `X` | float | Sum of all per-frame mixture log-probabilities. |
| `responsibilities` | `X`, `hard: bool = False` | np.ndarray | Shares `r_tm`; they sum to 1 over the bumps for each frame. |
| `m_step` | `X`, `resp`, `sample_weight=None`, `update_weights: bool = True`, `update_means: bool = True`, `update_variances: bool = True` | None | Weighted averages. `sample_weight` lets an HMM pass in state shares gamma_t(j). |
| `from_data` | `X`, `n_components: int`, `rng=None`, `var_floor: float = 1e-3`, `init_centers=None` (classmethod) | DiagonalGMM | Initialise with k-means: centres, group fractions, group variances. |
| `fit` | `X`, `n_iter: int = 100`, `tol: float = 1e-5`, `sample_weight=None`, `hard: bool = False`, `**m_step_flags` | list[float] | Alternate E and M steps from the current parameters; returns avg log-lik per iteration. |
| `fit_data` | `X`, `n_components: int`, `n_iter: int = 100`, `tol: float = 1e-5`, `rng=None`, `var_floor: float = 1e-3` (classmethod) | DiagonalGMM | Convenience: k-means init then EM. |
| `sample` | `n: int`, `rng=None` | np.ndarray | Draws `n` component ids from the mixture weights and independently samples diagonal Gaussians; output `(n, n_features)`. |

---

### Sub-package `asrkit.acoustic`

Trainable classical acoustic models and isolated-word recognition. The frame and utterance scoring protocols allow other compatible models to be substituted.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `FrameScorer`, `UtteranceScorer`, `GMMHMM`, `HybridScorer`, `scaled_log_likelihoods`, `state_priors`, `IsolatedWordRecognizer`. |

#### Module `asrkit.acoustic.base`

Protocols describing acoustic model interfaces; the frame-level interface maps features `(T, D)` to state log-likelihoods `(T, S)`.

**Class `FrameScorer`** (Protocol): Runtime-checkable protocol for frame-level acoustic models.

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `log_likelihoods` | `X: np.ndarray` | np.ndarray | Return `(T, S)` log-scores for a `(T, D)` feature matrix. |

**Class `UtteranceScorer`** (Protocol): Runtime-checkable protocol for acoustic models scoring a whole observation sequence.

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `score` | `obs` | float | Log-probability of the observation sequence summed over alignments (forward). |
| `viterbi_score` | `obs` | float | Log-probability of the best single alignment. |

#### Module `asrkit.acoustic.gmm_hmm`

GMM-HMM: a left-to-right HMM whose states each own a Gaussian mixture.

**Class `GMMHMM`**: A left-to-right word/phone acoustic model with a diagonal GMM emission distribution per state.

`GMMHMM(n_states: int, n_mix: int = 1, self_loop: float = 0.5, var_floor: float = 1e-3, min_transition: float = 1e-3, seed: int = 0)`.

| Attribute | Type | Description |
|---|---|---|
| `n_states` | int | Number of left-to-right states. |
| `n_mix` | int | Requested Gaussian components per state. |
| `var_floor` | float | Minimum diagonal variance used during fitting. |
| `min_transition` | float | Lower bound on learned stay/move probabilities in hard-alignment training. |
| `seed` | int | Seed for per-state mixture initialization. |
| `pi` | np.ndarray | Initial-state probability vector `(N,)`. |
| `A` | np.ndarray | Transition matrix `(N, N)` initialized from `self_loop`. |
| `gmms` | list[DiagonalGMM \| None] | One fitted GMM per state; initially `None`. |
| `alignments_` | list[np.ndarray] | State alignments, created after Viterbi training. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `final_state` | property | int | Index of the last state (`n_states - 1`), the required end state. |
| `log_obs` | `X` | np.ndarray | `(T, N)` matrix `log b_j(x_t)`. |
| `log_likelihoods` | `X` | np.ndarray | Alias of `log_obs`; implements the `FrameScorer` interface. |
| `score` | `X` | float | log P(X \| lambda), summed over all alignments; the word must end in its last state. |
| `decode` | `X` | ViterbiResult | Runs Viterbi with the learned GMM emissions and required last state; returns trellis, back-pointers, path and score. |
| `viterbi_score` | `X` | float | Returns `decode(X).log_prob`, the best path score. |
| `align` | `X` | np.ndarray | Forced alignment of this word's states to the frames. |
| `fit` | `sequences: Sequence[np.ndarray]`, `method: str = "viterbi"`, `n_iter: int = 20`, `update_transitions: bool = True` | list[dict] | Initialises each state's GMM using a flat alignment, then trains the model. `method` is `"viterbi"` (hard) or `"baum_welch"` / `"em"` (soft); `update_transitions` controls transition re-estimation. Returns per-iteration dictionaries with `iteration` and either `log_prob`, `n_changed` (Viterbi) or `log_likelihood` (Baum–Welch). |

#### Module `asrkit.acoustic.hybrid`

Hybrid neural-network / HMM scoring: a frame classifier outputs posteriors `P(state | x)`; dividing by the state prior gives scaled likelihoods that take the place of GMM scores in the HMM algorithms.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `state_priors`, `scaled_log_likelihoods`, `HybridScorer`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `state_priors` | `alignments: Sequence[Sequence[int]]`, `n_states: int`, `smoothing: float = 1.0` | np.ndarray | Log state priors `log P(s)` from frame-level alignments (one state id per frame, per utterance). `smoothing` is added to every state count so that states never seen in the alignments keep a small non-zero prior instead of `-inf`. Returns shape `(n_states,)`; `exp` of it sums to 1. |
| `scaled_log_likelihoods` | `log_posteriors`, `log_priors`, `prior_scale: float = 1.0` | np.ndarray | `log P(s \| x_t) - prior_scale * log P(s)` for every frame: `(T, S)` scores for the HMM. `log_posteriors` is `(T, S)`; `log_priors` is `(S,)`. `prior_scale` below 1 weakens the prior correction (a common tuning knob); `1` is the exact Bayes correction. |

**Class `HybridScorer`**: A `asrkit.acoustic.FrameScorer` built from a frame-classification network. `posterior_fn(X)` maps features `(T, D)` to `(T, S)` log-posteriors over HMM states (or logits when `from_logits=True`). `log_priors` is `(S,)`, e.g. from `state_priors`. Plug the scorer into the HMM algorithms through `log_likelihoods(X)`, exactly as a GMM would be.

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `__init__` | `posterior_fn: Callable[[np.ndarray], np.ndarray]`, `log_priors`, `prior_scale: float = 1.0`, `from_logits: bool = False` | None | Stores the network function, the log priors, the prior scale and whether the network outputs logits. |
| `log_likelihoods` | `X` | np.ndarray | `(T, S)` scaled log-likelihoods for a `(T, D)` feature matrix. |

#### Module `asrkit.acoustic.recognizer`

Isolated-word recognition: score the audio with every word model and keep the best.

**Class `IsolatedWordRecognizer`**: Scores an observation sequence against named acoustic models and selects the word with the largest log score.

`IsolatedWordRecognizer(models: Mapping[str, UtteranceScorer])`.

| Attribute | Type | Description |
|---|---|---|
| `models` | dict[str, UtteranceScorer] | Copy of word-to-model mapping. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `scores` | `obs`, `method: str = "forward"` | dict[str, float] | Returns a mapping from word to log score using each model's `score` (`"forward"`) or `viterbi_score` (`"viterbi"`); invalid method raises `ValueError`. |
| `recognize` | `obs`, `method: str = "forward"` | tuple[str, dict[str, float]] | -> `(best_word, {word: log_score})`. |

---

### Sub-package `asrkit.sequence`

Alignment-free sequence objectives: CTC and transducer lattices, log-likelihoods, losses, gradients, Viterbi alignment and brute-force reference calculations.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `CTCTopology`, `collapse`, `ctc_min_frames`, `ctc_is_feasible`, `extend_labels`, `ctc_topology`, `ctc_forward`, `ctc_backward`, `ctc_log_likelihood`, `ctc_loss`, `ctc_posteriors`, `ctc_loss_and_grad`, `ctc_loss_batch`, `ctc_align`, `count_ctc_alignments`, `enumerate_ctc_alignments`, `ctc_brute_force_log_prob`, `transducer_forward`, `transducer_backward`, `transducer_log_likelihood`, `transducer_loss`, `transducer_loss_and_grad`, `transducer_align`, `count_transducer_alignments`, `transducer_brute_force_log_prob`, `sequence_cross_entropy`. |

#### Module `asrkit.sequence.ctc`

CTC sums the probabilities of all frame-symbol paths that collapse to the transcript. `T` is input frames, `U` target labels, `V` vocabulary size including blank; the dynamic-programming lattice has `2U + 1` states, input log-probabilities `(T, V)`.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `CTCTopology`, `collapse`, `ctc_min_frames`, `ctc_is_feasible`, `extend_labels`, `ctc_topology`, `ctc_forward`, `ctc_backward`, `ctc_log_likelihood`, `ctc_loss`, `ctc_posteriors`, `ctc_loss_and_grad`, `ctc_loss_batch`, `ctc_align`, `count_ctc_alignments`, `enumerate_ctc_alignments`, `ctc_brute_force_log_prob`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `collapse` | `path: Sequence[int]`, `blank: int = 0` | list[int] | CTC collapse `B`: merge consecutive repeats first, then remove blanks. The order matters: `a, blank, a` collapses to `a, a` while `a, a` collapses to `a`. |
| `ctc_min_frames` | `labels: Sequence[int]` | int | Fewest frames that can hold `labels`: `U + R` (`R` = adjacent equal pairs, each needs a blank). |
| `ctc_is_feasible` | `n_frames: int`, `labels: Sequence[int]` | bool | `True` when at least one alignment exists, i.e. `n_frames >= U + R`. |
| `extend_labels` | `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | Interleave blanks: `[a, b] -> [blank, a, blank, b, blank]` (length `2U + 1`). |
| `ctc_topology` | `labels: Sequence[int]`, `blank: int = 0` | CTCTopology | Build the CTC HMM (`2U + 1` states) for a transcript. |
| `ctc_forward` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | Forward lattice `log alpha` of shape `(T, 2U + 1)`. `alpha[t, s]` is the log of the total score of all partial paths over frames `0..t` that end in state `s` (the emission of frame `t` is included). A cell adds the cells that point into it (stay, move on, and the skip over a blank when the two neighbouring labels differ) and multiplies by its own emission. |
| `ctc_backward` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | Backward lattice `log beta` of shape `(T, 2U + 1)`. `beta[t, s]` is the log score of all ways to finish from state `s` at frame `t` (the emission of frame `t` is included, as in `alpha`). |
| `ctc_log_likelihood` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | `log P(y \| X)`: sum over every alignment that collapses to `labels` (`-inf` if none fits). |
| `ctc_loss` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | CTC loss `-log P(y \| X)`; `inf` when `T < U + R` (no alignment fits). |
| `ctc_posteriors` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | Per-frame symbol posteriors `gamma[t, k] = P(pi_t = k \| X, y)` of shape `(T, V)`. Rows sum to 1. Raises `ValueError` if no alignment exists. |
| `ctc_loss_and_grad` | `x`, `labels: Sequence[int]`, `blank: int = 0`, `from_logits: bool = True` | tuple[float, np.ndarray] | Loss and its gradient with respect to the network output. `x` is `(T, V)` logits (`from_logits=True`: a softmax is applied and the gradient is with respect to the logits, `softmax - gamma`) or log-probabilities (`from_logits=False`: gradient with respect to each log-probability, `-gamma`). If no alignment exists the loss is `inf` and the gradient is all zeros. |
| `ctc_loss_batch` | `log_probs`, `input_lengths`, `targets`, `target_lengths`, `blank: int = 0`, `reduction: str = "mean"`, `zero_infinity: bool = False` | np.ndarray or float | CTC loss for a padded batch. `log_probs` `(B, T_max, V)`; `targets` `(B, U_max)` padded with anything; lengths `(B,)`. `reduction`: `"none"` (per-sequence array), `"sum"`, or `"mean"` (each loss divided by its target length, then averaged over the batch). `zero_infinity` replaces `inf` (infeasible sequences) by 0 so that one bad utterance does not poison the batch. |
| `ctc_align` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | tuple[np.ndarray, float] | Best single alignment (Viterbi on the CTC lattice): `(path, log_prob)`. `path` has one symbol id per frame and collapses to `labels`. Raises `ValueError` when `T < U + R`. |
| `count_ctc_alignments` | `n_frames: int`, `labels: Sequence[int]`, `blank: int = 0` | int | Number of alignments of length `n_frames` that collapse to `labels` (exact integer, by DP). |
| `enumerate_ctc_alignments` | `n_frames: int`, `labels: Sequence[int]`, `blank: int = 0`, `max_paths: int = 2_000_000` | list[tuple[int, ...]] | List every alignment of length `n_frames` that collapses to `labels` (brute force). Only symbols that occur in `labels` (plus the blank) can appear in such an alignment, so the search is `(distinct labels + 1) ** n_frames`; `ValueError` is raised if that exceeds `max_paths`. |
| `ctc_brute_force_log_prob` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | `log P(y \| X)` by listing every alignment (reference for `ctc_log_likelihood`). |

**Class `CTCTopology`** (dataclass): CTC topology represented as an HMM over the blank-interleaved label sequence, with unit weights on allowed transitions.

`CTCTopology(states, log_pi, log_A, final_states)`.

| Attribute | Type | Description |
|---|---|---|
| `states` | np.ndarray | Extended labels including blanks, length `2U + 1`. |
| `log_pi` | np.ndarray | Log starting weights (0 for allowed starts, `-inf` otherwise). |
| `log_A` | np.ndarray | Log transition weights (0 for allowed transitions, `-inf` otherwise). |
| `final_states` | np.ndarray | Indices of permitted end states. |

#### Module `asrkit.sequence.transducer`

RNN-T loss on a time-by-label grid. Joint log-probabilities have shape `(T, U + 1, V)`; blank advances time, a label advances the output-label position, and a terminal blank completes the path.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `transducer_forward`, `transducer_backward`, `transducer_log_likelihood`, `transducer_loss`, `transducer_loss_and_grad`, `transducer_align`, `count_transducer_alignments`, `transducer_brute_force_log_prob`, `sequence_cross_entropy`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `transducer_forward` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | `log alpha` of shape `(T, U + 1)`: total score of all paths from `(0, 0)` to node `(t, u)`. `alpha[t, u]` combines arriving by a blank from `(t - 1, u)` and by label `y_u` from `(t, u - 1)`. |
| `transducer_backward` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | np.ndarray | `log beta` of shape `(T + 1, U + 1)`: total score of finishing from node `(t, u)`. Row `T` is a virtual end row: `beta[T, U] = 0` and the rest is `-inf`. |
| `transducer_log_likelihood` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | `log P(y \| X)`: sum over every grid path (the closing blank at `(T - 1, U)` is included). |
| `transducer_loss` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | Transducer loss `-log P(y \| X)`. |
| `transducer_loss_and_grad` | `x`, `labels: Sequence[int]`, `blank: int = 0`, `from_logits: bool = True` | tuple[float, np.ndarray] | Loss and gradient with respect to the joint output, shape `(T, U + 1, V)`. With `from_logits` a softmax over the last axis is applied and the gradient is with respect to the logits; otherwise it is with respect to the log-probabilities (minus the arc occupancies). |
| `transducer_align` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | tuple[np.ndarray, float] | Best single grid path (Viterbi): `(symbols, log_prob)`. `symbols` holds one id per step of the path, `T + U` steps in all: a blank (move one frame to the right) or the next label (move one row up), ending with the blank that leaves the last frame. Dropping the blanks gives `labels`; the frame of step `k` is the number of blanks before it. This is the transducer counterpart of `ctc_align`: the same recursion as the forward pass with `max` in place of the sum. |
| `count_transducer_alignments` | `n_frames: int`, `n_labels: int` | int | Number of grid paths for `T` frames and `U` labels: `C(T - 1 + U, U)`. |
| `transducer_brute_force_log_prob` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | `log P(y \| X)` by listing every grid path (reference for small problems). |
| `sequence_cross_entropy` | `logits`, `targets`, `lengths=None`, `label_smoothing: float = 0.0`, `ignore_index: int \| None = None` | float | Mean token cross-entropy of an attention decoder trained with teacher forcing. `logits` `(B, L, V)` (or `(L, V)`), `targets` `(B, L)` ids. There is no alignment to sum over: each position is an ordinary classification. `lengths` masks padding; `ignore_index` also masks targets with that id. `label_smoothing` mixes the one-hot target with a uniform one. |

---

### Sub-package `asrkit.neural`

NumPy-only forward-pass neural components: neural operations, convolutions, attention, masks, recurrent networks, subsampling, Conformer encoder and transducer networks. Parameters are arrays or nested dictionaries of arrays; there is no neural training framework.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `sigmoid`, `softmax`, `log_softmax`, `relu`, `elu`, `swish`, `glu`, `layer_norm`, `batch_norm_infer`, `linear`, `conv_output_length`, `conv1d`, `conv_transpose1d`, `depthwise_conv1d`, `receptive_field`, `receptive_field_seconds`, `kernel_span_s`, `padding_mask`, `causal_mask`, `chunk_mask`, `window_mask`, `algorithmic_latency_s`, `scaled_dot_product_attention`, `multi_head_attention`, `sinusoidal_positions`, `relative_positional_encoding`, `rel_shift`, `rel_multi_head_attention`, `init_attention_params`, `init_lstm_params`, `lstm_forward`, `bilstm_forward`, `subsampled_length`, `frame_rate_hz`, `frames_in_window`, `CTCBudget`, `ctc_budget`, `max_ctc_subsampling`, `frame_stack_subsample`, `init_conv_subsampling`, `conv_subsample`, `layer_cost`, `context_table`, `ConformerConfig`, `init_conformer_block`, `conformer_block`, `init_conformer_encoder`, `conformer_encoder`, `count_parameters`, `CodecNetConfig`, `codec_downsampling`, `init_codec_encoder`, `codec_encoder`, `init_codec_decoder`, `codec_decoder`, `init_prediction_network`, `prediction_network`, `prediction_step`, `init_joint_network`, `joint_logits`, `joint_log_probs`, `joint_grid`, `make_transducer_fns`. |

#### Module `asrkit.neural.ops`

Elementwise and normalisation primitives (forward only, plain NumPy).

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `sigmoid`, `softmax`, `log_softmax`, `relu`, `elu`, `swish`, `glu`, `layer_norm`, `batch_norm_infer`, `linear`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `sigmoid` | `x` | np.ndarray | Logistic function, stable for large `\|x\|`. |
| `log_softmax` | `x`, `axis: int = -1` | np.ndarray | `log softmax` along `axis`. |
| `softmax` | `x`, `axis: int = -1` | np.ndarray | Softmax along `axis` (rows sum to 1). |
| `relu` | `x` | np.ndarray | `max(x, 0)`. |
| `elu` | `x`, `alpha: float = 1.0` | np.ndarray | Exponential linear unit: `x` for `x > 0`, `alpha * (exp(x) - 1)` otherwise. |
| `swish` | `x` | np.ndarray | `x * sigmoid(x)` (a smooth ReLU, also called SiLU). |
| `glu` | `x`, `axis: int = -1` | np.ndarray | Gated linear unit: split `axis` in two halves; one half decides how much of the other passes. |
| `layer_norm` | `x`, `gamma=None`, `beta=None`, `eps: float = 1e-5` | np.ndarray | Normalise the last axis to zero mean and unit variance, then scale and shift. |
| `batch_norm_infer` | `x`, `mean`, `var`, `gamma=None`, `beta=None`, `eps: float = 1e-5` | np.ndarray | Inference-mode batch normalisation with stored statistics (per channel on the last axis). It looks at one frame at a time, so it is causal. |
| `linear` | `x`, `w`, `b=None` | np.ndarray | `x @ w + b` with `w` of shape `(in, out)`. |

#### Module `asrkit.neural.conv`

1-D convolutions over time, and receptive-field arithmetic.

| Global variable | Type | Description |
|---|---|---|
| `Padding` | type alias | `Union[str, int, tuple]`: string mode or numeric padding specification. |
| `__all__` | list[str] | Public names: `conv_output_length`, `conv1d`, `conv_transpose1d`, `depthwise_conv1d`, `receptive_field`, `receptive_field_seconds`, `kernel_span_s`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `conv_output_length` | `n: int`, `kernel: int`, `stride: int = 1`, `padding: int = 0`, `dilation: int = 1` | int | Output length of a convolution: `floor((n + 2 p - d (k - 1) - 1) / s) + 1` (`p` per side). |
| `conv1d` | `x`, `w`, `b=None`, `stride: int = 1`, `padding: Padding = "same"` | np.ndarray | Convolution over time. `x` `(T, C_in)`, `w` `(K, C_in, C_out)` -> `(T_out, C_out)`. `padding="same"` keeps `ceil(T / stride)` frames, `"causal"` pads only on the left so frame `t` never sees the future, `"valid"` pads nothing. |
| `conv_transpose1d` | `x`, `w`, `b=None`, `stride: int = 1`, `trim: tuple = (0, 0)` | np.ndarray | Transposed convolution (upsampling by `stride`). `x` `(T, C_in)`, `w` `(K, C_in, C_out)`. Every input frame writes a copy of the kernel, scaled by that frame, `stride` samples after the previous one, and overlapping copies add. The full output has `(T - 1) * stride + K` frames; `trim=(left, right)` removes that many frames from the two ends. With `K=2 * stride` and `trim` summing to `K - stride` the output has exactly `T * stride` frames. |
| `depthwise_conv1d` | `x`, `w`, `b=None`, `padding: Padding = "same"` | np.ndarray | One filter per channel. `x` `(T, C)`, `w` `(K, C)` -> `(T, C)` (stride 1). |
| `receptive_field` | `layers: Sequence[tuple]` | tuple | Receptive field of a stack of `(kernel, stride)` layers -> `(frames, jump)`. `frames` is how many input frames one output frame depends on; `jump` is the input-frame distance between two neighbouring output frames (the total stride). |
| `receptive_field_seconds` | `layers: Sequence[tuple]`, `frame_shift_s: float` | float | Receptive field in seconds for input frames `frame_shift_s` apart. |
| `kernel_span_s` | `kernel: int`, `frame_shift_s: float` | float | Time covered by one convolution kernel on frames `frame_shift_s` apart (`kernel * frame_shift_s`). |

#### Module `asrkit.neural.masks`

Attention masks (`True` = may attend) and streaming-delay arithmetic.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `padding_mask`, `causal_mask`, `chunk_mask`, `window_mask`, `algorithmic_latency_s`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `padding_mask` | `lengths`, `max_len: int \| None = None` | np.ndarray | `(B, T)` mask: `True` for real frames, `False` for padding. |
| `causal_mask` | `T: int` | np.ndarray | `(T, T)`: frame `i` sees frames `j <= i` (the past and itself). |
| `window_mask` | `T: int`, `left: int \| None = None`, `right: int = 0` | np.ndarray | `(T, T)`: frame `i` sees `i - left .. i + right` (`left=None`: the whole past). |
| `chunk_mask` | `T: int`, `chunk_size: int`, `left_chunks: int \| None = None` | np.ndarray | `(T, T)` chunked attention: a frame sees its whole chunk and a cached window of earlier chunks. `left_chunks=None` keeps all earlier chunks, `0` only the current one. |
| `algorithmic_latency_s` | `chunk_size: int`, `frame_shift_s: float`, `lookahead_frames: int = 0`, `kind: str = "worst"` | float | Delay added by chunking before a frame can be emitted (model compute time not included). A frame at position `p` of a chunk waits for the `chunk_size - 1 - p` frames after it, plus `lookahead_frames`. `kind="worst"` is the first frame of the chunk, `"mean"` the average. `chunk_size=1, lookahead=0` is a fully causal encoder (delay 0). |

#### Module `asrkit.neural.attention`

Self-attention: scaled dot-product, multi-head, and relative-position attention.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `scaled_dot_product_attention`, `multi_head_attention`, `sinusoidal_positions`, `relative_positional_encoding`, `rel_shift`, `rel_multi_head_attention`, `init_attention_params`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `scaled_dot_product_attention` | `q`, `k`, `v`, `mask=None` | tuple[np.ndarray, np.ndarray] | `softmax(q k^T / sqrt(d)) v` -> `(output, weights)`. `q` `(..., Tq, d)`, `k` `(..., Tk, d)`, `v` `(..., Tk, dv)`; `mask` broadcastable to `(..., Tq, Tk)` with `True` where attention is allowed. A query that may attend to nothing gets all-zero weights. Cost: `O(Tq Tk d)`: quadratic in the length. |
| `init_attention_params` | `rng`, `d_model: int`, `n_heads: int`, `relative: bool = False` | dict | Random projection weights (`wq, wk, wv, wo`; plus `wpos, u, v` when `relative`). |
| `multi_head_attention` | `x`, `params: dict`, `n_heads: int`, `mask=None`, `context=None` | tuple[np.ndarray, np.ndarray] | Multi-head attention over `x` `(T, D)`; with `context` `(Tc, D)` it is cross-attention. Returns `(output (T, D), weights (n_heads, T, Tc))`. Self-attention is a sum over frames, so it does not know the order unless positions are added to `x` or used in the scores. |
| `sinusoidal_positions` | `T: int`, `d_model: int`, `offset: int = 0` | np.ndarray | Absolute sinusoidal position vectors `(T, d_model)` (`d_model` even). |
| `relative_positional_encoding` | `T: int`, `d_model: int` | np.ndarray | Sinusoids for relative distances `T - 1, T - 2, ..., 0, ..., -(T - 1)`: shape `(2T - 1, d_model)`. |
| `rel_shift` | `x` | np.ndarray | Pick, for query `i` and key `j`, the column of `x` `(..., T, 2T - 1)` that holds distance `i - j`. Result `(..., T, T)`: `out[i, j] = x[i, T - 1 - i + j]`. |
| `rel_multi_head_attention` | `x`, `params: dict`, `n_heads: int`, `mask=None` | tuple[np.ndarray, np.ndarray] | Self-attention whose scores depend on the *distance* between two frames, not on their numbers. `score(i, j) = ((q_i + u) . k_j + (q_i + v) . r_{i-j}) / sqrt(d_head)` with learned global biases `u`, `v` and a projection `wpos` of the relative sinusoids. A model trained on short clips can then be run on longer ones. Returns `(output, weights)`. |

#### Module `asrkit.neural.rnn`

LSTM and bidirectional LSTM (forward pass only).

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `init_lstm_params`, `lstm_forward`, `bilstm_forward`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `init_lstm_params` | `rng`, `input_dim: int`, `hidden: int` | dict | Random LSTM weights: `w (D, 4H)`, `u (H, 4H)`, `b (4H,)`; gate order input, forget, cell, output. |
| `lstm_step` | `x_t`, `h`, `c`, `p` | tuple[np.ndarray, np.ndarray] | Applies one LSTM recurrent step using the supplied weights; returns the next hidden and cell state. Available from this module (not re-exported by `asrkit.neural`). |
| `lstm_forward` | `x`, `params: dict`, `h0=None`, `c0=None`, `reverse: bool = False` | tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | Run an LSTM over `x` `(T, D)` -> `(outputs (T, H), (h, c))`. Each step waits for the previous one, so frames cannot be computed in parallel. `reverse=True` runs from the last frame to the first (outputs stay in time order). |
| `bilstm_forward` | `x`, `fwd_params: dict`, `bwd_params: dict` | np.ndarray | Forward and backward LSTM outputs concatenated: `(T, 2H)`. The backward half needs the end of the clip, so it cannot run on live audio. |

#### Module `asrkit.neural.subsampling`

Frame-rate reduction in front of an encoder, and the limit CTC puts on it.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `subsampled_length`, `frame_rate_hz`, `frames_in_window`, `CTCBudget`, `ctc_budget`, `max_ctc_subsampling`, `frame_stack_subsample`, `init_conv_subsampling`, `conv_subsample`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `subsampled_length` | `n_frames: int`, `layers: Sequence[tuple]` | int | Frames left after a stack of `(kernel, stride, padding_per_side)` convolutions. |
| `frame_rate_hz` | `frame_shift_s: float`, `factor: int = 1` | float | Encoder frames per second after subsampling by `factor`. |
| `frames_in_window` | `window_s: float`, `frame_shift_s: float`, `factor: int = 1` | int | Encoder frames that cover a fixed window (e.g. a padded 30 s clip). |
| `ctc_budget` | `n_frames: int`, `factor: int`, `n_labels: int`, `n_repeats: int = 0` | CTCBudget | Does CTC still fit after subsampling by `factor`? Needs `ceil(T / factor) >= U + R`. If it does not, `P(y \| X) = 0` and the loss is infinite. Fixes: less subsampling, or fewer labels (e.g. subword tokens instead of characters). |
| `max_ctc_subsampling` | `n_frames: int`, `labels: Sequence[int]` | int | Largest integer factor with `ceil(T / factor) >= U + R` for these labels (0 if even factor 1 fails). |
| `frame_stack_subsample` | `x`, `factor: int` | np.ndarray | Stack `factor` consecutive frames into one: `(T, D) -> (ceil(T / factor), D * factor)` (end zero-padded). |
| `init_conv_subsampling` | `rng`, `in_dim: int`, `channels: int`, `n_layers: int = 2`, `kernel: int = 3` | list | Random weights for `n_layers` strided convolutions (`in_dim -> channels -> ... -> channels`). |
| `conv_subsample` | `x`, `params: list`, `stride: int = 2` | np.ndarray | Strided convolutions with ReLU: every layer divides the frame count by `stride` (`ceil`). Fewer, wider frames make every later layer cheaper (attention is quadratic in the frame count). |

**Class `CTCBudget`** (NamedTuple): Named tuple describing CTC frame feasibility after encoder subsampling.

`CTCBudget(frames, needed, ok)`.

| Attribute | Type | Description |
|---|---|---|
| `frames` | int | Frame count after subsampling. |
| `needed` | int | Minimum CTC frame count `U + R`. |
| `ok` | bool | Whether the subsampled frame count meets the CTC minimum. |

#### Module `asrkit.neural.cost`

Reference operation-count and context comparisons for encoder blocks.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `layer_cost`, `context_table`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `layer_cost` | `kind: str`, `n_frames: int`, `d_model: int`, `kernel: int = 31` | int | Dominant multiply-add count of one layer on `n_frames` frames of width `d_model`. `"cnn"`: `T k d^2` (full convolution) - linear in `T`;; `"depthwise_cnn"`: `T k d` - linear in `T`;; `"bilstm"`: two directions x 4 gates x (input + recurrent) matrices: `16 T d^2` - linear in `T`;; `"attention"`: projections `4 T d^2` plus scores and mixing `2 T^2 d` - quadratic in `T`. |
| `context_table` | none | dict | Comparison of the three families: how far it sees, cost in `T`, parallel over frames, live audio. |

#### Module `asrkit.neural.conformer`

Conformer block and encoder forward pass, with configurable convolution, macaron feed-forward, activation and attention-position/masking switches.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `ConformerConfig`, `init_conformer_block`, `conformer_block`, `init_conformer_encoder`, `conformer_encoder`, `count_parameters`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `init_conformer_block` | `rng`, `cfg: ConformerConfig` | dict | Random parameters for one block (only the parts the config uses). |
| `conformer_block` | `x`, `params: dict`, `cfg: ConformerConfig` | np.ndarray | One block on `x` `(T, d_model)` -> `(T, d_model)`. `x + 1/2 FF` -> `+ MHSA` -> `+ Conv` -> `+ 1/2 FF` -> LayerNorm (with a single full `FF` in place of the two halves when `macaron` is off). The convolution module is: LayerNorm, pointwise convolution doubling the channels, GLU gate, depthwise convolution, batch norm, activation, pointwise convolution. |
| `init_conformer_encoder` | `rng`, `cfg: ConformerConfig`, `n_blocks: int`, `in_dim: int`, `n_subsampling_layers: int = 2` | dict | Parameters of a full encoder: strided-convolution subsampling, input projection, `n_blocks` blocks. |
| `conformer_encoder` | `x`, `params: dict`, `cfg: ConformerConfig`, `stride: int = 2` | np.ndarray | Log-mel frames `(T, D)` -> encoder columns `(ceil(T / stride ** L), d_model)`. With `relative_positions=False` sinusoidal absolute positions are added after the projection. |
| `count_parameters` | `params` | int | Total number of array elements in a (nested) parameter structure. |

**Class `ConformerConfig`** (frozen dataclass): Immutable Conformer block shape and ablation controls. Validates divisibility by `n_heads`, activation and kernel size.

Chunked attention uses `chunk_size` and `left_chunks`; when `causal` is enabled, attention sees no future frames unless chunking is configured. Chunked or causal configurations use causal convolution.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `d_model` | int | `64` | Encoder/model width; must divide evenly by `n_heads`. |
| `n_heads` | int | `4` | Number of attention heads. |
| `d_ff` | int | `256` | Feed-forward hidden width. |
| `kernel_size` | int | `15` | Depthwise convolution kernel width (at least 1). |
| `macaron` | bool | `True` | Two half-step feed-forward layers instead of one full step. |
| `use_conv` | bool | `True` | Enable convolution module. |
| `activation` | str | `"swish"` | `"swish"` or `"relu"`. |
| `relative_positions` | bool | `True` | Use relative-position attention; otherwise use absolute positions at encoder input. |
| `causal` | bool | `False` | Mask attention to the past and use causal convolution. |
| `chunk_size` | int \| None | `None` | Optional chunk length in frames; enables chunked attention and causal convolution. |
| `left_chunks` | int \| None | `None` | Number of previous chunks visible; `None` allows all previous chunks. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `with_` | `**kw` | ConformerConfig | Copy with some fields changed (e.g. `cfg.with_(use_conv=False)` for an ablation). |

#### Module `asrkit.neural.codec_nets`

Convolutional encoder and decoder of a neural audio codec (forward pass only). Weights are plain arrays; there is no training.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `CodecNetConfig`, `codec_downsampling`, `init_codec_encoder`, `codec_encoder`, `init_codec_decoder`, `codec_decoder`. |

**Class `CodecNetConfig`** (frozen dataclass): Shape of the codec networks. `channels` is the width after the input convolution (doubled by every strided block); `dim` the size of one latent vector; `strides` the downsampling factor of each encoder block (the decoder uses them in reverse order); `n_lstm_layers` the depth of the recurrent layer; `kernel` the kernel of the first and last convolution; `causal` selects left-only padding. Validates its fields.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `channels` | int | `32` | Width after the input convolution (doubled by every strided block); at least 2. |
| `dim` | int | `128` | Size of one latent vector. |
| `strides` | tuple | `(2, 4, 5, 8)` | Downsampling factor of each encoder block; the decoder uses them in reverse order. |
| `n_lstm_layers` | int | `2` | Depth of the recurrent layer (0 disables it). |
| `kernel` | int | `7` | Kernel of the first and last convolution. |
| `causal` | bool | `False` | Left-only padding, so a latent frame never depends on later samples (streaming). |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `codec_downsampling` | `strides: Sequence[int]` | int | Total downsampling factor `prod(strides)`: samples per latent frame. |
| `init_codec_encoder` | `rng`, `cfg: CodecNetConfig = CodecNetConfig(channels=32, dim=128, strides=(2, 4, 5, 8), n_lstm_layers=2, kernel=7, causal=False)`, `in_channels: int = 1` | dict | Random encoder weights for `cfg` (`rng` is a seed or a `numpy.random.Generator`). |
| `codec_encoder` | `x`, `params: dict`, `cfg: CodecNetConfig = CodecNetConfig(channels=32, dim=128, strides=(2, 4, 5, 8), n_lstm_layers=2, kernel=7, causal=False)` | np.ndarray | Waveform `(n,)` (or `(n, C)`) -> latent frames `(ceil(n / prod(strides)), dim)`. |
| `init_codec_decoder` | `rng`, `cfg: CodecNetConfig = CodecNetConfig(channels=32, dim=128, strides=(2, 4, 5, 8), n_lstm_layers=2, kernel=7, causal=False)`, `out_channels: int = 1` | dict | Random decoder weights for `cfg`: the mirror image of `init_codec_encoder`. |
| `codec_decoder` | `z`, `params: dict`, `cfg: CodecNetConfig = CodecNetConfig(channels=32, dim=128, strides=(2, 4, 5, 8), n_lstm_layers=2, kernel=7, causal=False)` | np.ndarray | Latent frames `(T, dim)` -> waveform `(T * prod(strides),)` (`(n, C)` for several channels). |

#### Module `asrkit.neural.transducer_nets`

Prediction and joint networks of a transducer (forward pass, NumPy).

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `init_prediction_network`, `prediction_network`, `prediction_step`, `init_joint_network`, `joint_logits`, `joint_log_probs`, `joint_grid`, `make_transducer_fns`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `init_prediction_network` | `rng`, `vocab_size: int`, `embed_dim: int`, `hidden: int` | dict | Embedding table `(V, E)` and one LSTM layer. |
| `prediction_step` | `params: dict`, `state`, `token: int` | tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | Feed one label -> `(vector (H,), new_state)`; `state=None` starts from zeros. |
| `prediction_network` | `params: dict`, `labels: Sequence[int]`, `start_token: int = 0` | np.ndarray | Vectors for every prefix of `labels`: `(U + 1, H)`; row `u` has seen `start_token, y_1..y_u`. |
| `init_joint_network` | `rng`, `enc_dim: int`, `pred_dim: int`, `joint_dim: int`, `vocab_size: int` | dict | Projections of the encoder and prediction vectors and the output layer (`vocab_size` includes blank). |
| `joint_logits` | `params: dict`, `enc`, `pred` | np.ndarray | `W_o tanh(W_e enc + W_p pred + b) + b_o`; `enc` and `pred` broadcast against each other. |
| `joint_log_probs` | `params: dict`, `enc`, `pred` | np.ndarray | Log-softmax of `joint_logits`. |
| `joint_grid` | `params: dict`, `enc`, `pred` | np.ndarray | All `(t, u)` pairs at once: `enc` `(T, De)`, `pred` `(U + 1, P)` -> log-probs `(T, U + 1, V)`. |
| `make_transducer_fns` | `pred_params: dict`, `joint_params: dict` | tuple | Callables for the transducer decoders: `(predict_fn, joint_fn)`. `predict_fn(state, token) -> (vector, state)` and `joint_fn(enc_t, vector) -> log_probs (V,)`. |

---

### Sub-package `asrkit.decoding`

CTC, transducer and attention-based decoding, language-model fusion, n-best rescoring and windowed long-form transcription.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `collapse_repeats`, `ctc_greedy_decode`, `ctc_prefix_beam_search`, `ctc_prefix_beam_search_lm`, `ctc_sequence_log_prob`, `rescore_nbest`, `transducer_greedy_decode`, `transducer_beam_search`, `greedy_attention_decode`, `beam_search_attention`, `detect_language`, `sample_from_log_probs`, `sample_decode`, `Segment`, `transcribe_long`. |

#### Module `asrkit.decoding.ctc`

CTC output decoding: greedy, prefix beam search, and prefix beam search fused with a language model.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `collapse_repeats` | `ids: Sequence[int]`, `blank: int = 0` | list[int] | CTC collapse: merge consecutive repeats, then drop blanks. |
| `ctc_greedy_decode` | `log_probs`, `blank: int = 0` | list[int] | Best label per frame, then collapse. `log_probs` is `(T, V)` (log-probabilities or logits). |
| `ctc_prefix_beam_search` | `log_probs`, `beam_size: int = 10`, `blank: int = 0`, `prune_top_k: int \| None = None` | list[tuple[list[int], float]] | Prefix beam search over `(T, V)` log-probabilities. Sums the probability of every frame-level path that collapses to the same label sequence, which can return a different (better) answer than greedy decoding. Returns `[(label_sequence, log_prob), ...]` best first. |
| `ctc_sequence_log_prob` | `log_probs`, `labels: Sequence[int]`, `blank: int = 0` | float | Total log-probability of a label sequence: the sum over all alignments that collapse to it (the CTC forward algorithm). |
| `ctc_prefix_beam_search_lm` | `log_probs`, `lm`, `beam_size: int = 10`, `blank: int = 0`, `lm_weight: float = 0.5`, `length_bonus: float = 0.0`, `prune_top_k: int \| None = None`, `use_end_symbol: bool = True` | list[tuple[list[int], float]] | Prefix beam search with a text-only language model added at decoding time (shallow fusion). The score of a transcript `y` is `log P_ctc(y \| X) + lm_weight * log P_lm(y) + length_bonus * \|y\|`. The language-model term is added every time a prefix is extended by a new label, so it can steer the search; `length_bonus` offsets the model's preference for short outputs. CTC alone scores every frame from the audio, so it has no model of spelling or of which words follow which. `lm` provides `log_prob(history, token)` and (if `use_end_symbol`) `end_log_prob(history)`; tokens are the same ids as the columns of `log_probs`. Returns `[(labels, fused_score), ...]` best first. |
| `rescore_nbest` | `hypotheses`, `lm`, `lm_weight: float = 0.5`, `length_bonus: float = 0.0`, `use_end_symbol: bool = True` | list[tuple[Sequence[int], float]] | Re-rank `[(labels, acoustic_log_prob), ...]` with `acoustic + lm_weight * log P_lm + length_bonus * len`. Returns `[(labels, fused_score), ...]` best first. |

#### Module `asrkit.decoding.transducer`

Greedy and time-synchronous beam decoding. `predict_fn(state, token)` returns `(vector, new_state)` and `joint_fn(enc_t, vector)` returns log-probabilities `(V,)`; blank advances time without emitting a label.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `transducer_greedy_decode`, `transducer_beam_search`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `transducer_greedy_decode` | `enc`, `predict_fn: Callable`, `joint_fn: Callable`, `blank: int = 0`, `max_symbols_per_step: int = 5`, `start_token: int \| None = None` | list[int] | Best symbol at every step; at most `max_symbols_per_step` labels per frame (guards endless loops). |
| `transducer_beam_search` | `enc`, `predict_fn: Callable`, `joint_fn: Callable`, `beam_size: int = 4`, `blank: int = 0`, `max_symbols_per_step: int = 3`, `prune_top_k: int \| None = None`, `start_token: int \| None = None` | list[list] | Time-synchronous beam search using prediction and joint callbacks, retaining up to `beam_size` hypotheses. Returns best-first two-element lists `[labels, log_prob]`. |

#### Module `asrkit.decoding.attention`

Greedy and beam sequence-to-sequence decoding and language identification. `step_fn(tokens)` receives the entire generated prefix (including the prompt) and returns next-token log-probabilities `(V,)`.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `greedy_attention_decode`, `beam_search_attention`, `detect_language`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `greedy_attention_decode` | `step_fn: Callable`, `prompt: Sequence[int]`, `eos: int`, `max_len: int = 200`, `suppress: Sequence[int] = ()` | list[int] | Append the most likely token until `eos` or `max_len`; returns the new tokens without `eos`. |
| `beam_search_attention` | `step_fn: Callable`, `prompt: Sequence[int]`, `eos: int`, `beam_size: int = 4`, `max_len: int = 200`, `length_penalty: float = 0.0`, `suppress: Sequence[int] = ()` | list[tuple[list[int], float]] | Beam search -> `[(tokens, score), ...]` best first (`eos` excluded from `tokens`). `score = sum log P / len ** length_penalty`: `0` ranks by total log-probability (favours short outputs), `1` by the average per token. |
| `detect_language` | `first_step_log_probs`, `language_ids: Sequence[int]` | tuple | Language identification with no separate model: leave the language token out of the prompt and compare the next-token probabilities of the language tokens -> `(best_id, {id: normalised probability})`. |

#### Module `asrkit.decoding.sampling`

Sampling from a language model: temperature, top-k and nucleus (top-p) sampling.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `sample_from_log_probs`, `sample_decode`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `sample_from_log_probs` | `log_probs`, `rng=None`, `temperature: float = 1.0`, `top_k: int \| None = None`, `top_p: float = 1.0` | int | Draw one token id from `log_probs` `(V,)`. `temperature` rescales the distribution (`< 1` sharper, `> 1` flatter); `top_k` keeps only the `k` likeliest tokens; `top_p` keeps the smallest set of likeliest tokens whose probabilities add up to at least `top_p`. The filters are applied after the temperature, and the kept tokens are renormalised. `temperature=0` returns the arg-max. |
| `sample_decode` | `step_fn: Callable`, `prompt: Sequence[int]`, `eos: int`, `rng=None`, `max_len: int = 200`, `temperature: float = 1.0`, `top_k: int \| None = None`, `top_p: float = 1.0`, `suppress: Sequence[int] = ()` | list[int] | Append sampled tokens until `eos` or `max_len`; returns the new tokens without `eos`. `step_fn(tokens)` gets every token so far (`prompt` included) and returns the next-token log-probabilities. `suppress` lists ids that may never be drawn. Same seed, same output. |

#### Module `asrkit.decoding.longform`

Runs a callback on fixed-size padded audio windows, optionally using the last segment's finish time to seek the next window.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `Segment`, `transcribe_long`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `transcribe_long` | `x`, `fs: float`, `transcribe_window: Callable`, `window_s: float = 30.0`, `strategy: str = "seek"` | tuple[list[Segment], list[float]] | Transcribe audio of any length -> `(segments, window_starts_s)`. `transcribe_window(chunk, offset_s)` receives exactly `window_s` of audio (zero-padded at the end) and returns `[(start, end, text), ...]` with times relative to the window. `strategy="fixed"`: windows start every `window_s` seconds. `strategy="seek"`: the next window starts where the last returned segment ended (if it ended before the window did); it falls back to a full step when no segment is returned. |

**Class `Segment`** (dataclass): Timed transcript segment; times are in seconds relative to the beginning of the original audio.

`Segment(start, end, text)`.

| Attribute | Type | Description |
|---|---|---|
| `start` | float | Start in seconds. |
| `end` | float | End in seconds. |
| `text` | str | Transcription of the segment. |

---

### Sub-package `asrkit.codec`

Neural-codec building blocks: bit-rate arithmetic, vector and residual quantisation, codec training objectives, an encoder / quantiser / decoder codec model and prompted generation with a codec language model. Depends on `neural`, `features`, `gmm` and `decoding`.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `raw_bit_rate`, `bits_per_code`, `codec_frame_rate`, `codec_bit_rate`, `compression_ratio`, `n_codebooks_for_bit_rate`, `bit_rate_table`, `VQResult`, `nearest_codeword`, `vq_encode`, `vq_decode`, `vector_quantize`, `train_codebook`, `commitment_loss`, `vq_backward`, `init_ema_state`, `ema_update_codebook`, `RVQResult`, `rvq_encode`, `rvq_decode`, `rvq_commitment_loss`, `train_rvq_codebooks`, `rvq_capacity`, `sample_n_codebooks`, `select_prompt`, `ar_training_pair`, `NARExample`, `nar_training_example`, `sum_codebook_embeddings`, `codec_ar_generate`, `codec_nar_generate`, `codec_zero_shot_generate`, `CodecConfig`, `NeuralCodec`, `time_domain_loss`, `mel_spectrogram`, `multiscale_spectral_loss`, `adversarial_generator_loss`, `discriminator_loss`, `feature_matching_loss`, `combine_losses`. |

#### Module `asrkit.codec.bitrate`

Bit-rate arithmetic for raw audio and for codecs built from codebook indices: an index into a codebook of `K` entries costs `log2 K` bits.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `raw_bit_rate`, `bits_per_code`, `codec_frame_rate`, `codec_bit_rate`, `compression_ratio`, `n_codebooks_for_bit_rate`, `bit_rate_table`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `raw_bit_rate` | `sample_rate: float`, `bits_per_sample: int = 16`, `channels: int = 1` | float | Bits per second of uncompressed PCM audio: `sample_rate * bits_per_sample * channels`. |
| `bits_per_code` | `codebook_size: int` | float | Bits needed to name one entry of a codebook with `codebook_size` entries: `log2(codebook_size)`. |
| `codec_frame_rate` | `sample_rate: float`, `strides: Sequence[int]` | float | Latent frames per second: `sample_rate / prod(strides)`. |
| `codec_bit_rate` | `frame_rate: float`, `n_codebooks: int`, `codebook_size: int` | float | Bits per second of a codec: `frame_rate * n_codebooks * log2(codebook_size)`. |
| `compression_ratio` | `raw_bps: float`, `coded_bps: float` | float | How many times smaller the coded stream is: `raw_bps / coded_bps`. |
| `n_codebooks_for_bit_rate` | `target_bps: float`, `frame_rate: float`, `codebook_size: int` | int | Largest number of codebooks whose bit rate does not exceed `target_bps`. Raises `ValueError` when even a single codebook is above the target. |
| `bit_rate_table` | `frame_rate: float`, `codebook_size: int`, `n_codebooks: Iterable[int]` | dict[int, float] | `{n_codebooks: bits per second}` for each entry of `n_codebooks`. |

#### Module `asrkit.codec.vq`

Vector quantisation: replace each vector by the index of its nearest codeword (k-means on the encoder output), with the straight-through gradient, commitment term and running-average codebook update.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `VQResult`, `nearest_codeword`, `vq_encode`, `vq_decode`, `vector_quantize`, `train_codebook`, `commitment_loss`, `vq_backward`, `init_ema_state`, `ema_update_codebook`. |

**Class `VQResult`** (dataclass): Result of `vector_quantize`: `ids` `(N,)` nearest-codeword indices, `quantized` `(N, D)` the codewords, `error` `(N,)` Euclidean distances to the original vectors.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `nearest_codeword` | `z`, `codebook` | np.ndarray | Index of the nearest codeword (Euclidean distance) for each row of `z`: `(N,)` integers. Ties go to the lowest index. `z` is `(N, D)` (or one vector `(D,)`), `codebook` `(K, D)`. |
| `vq_encode` | `z`, `codebook` | np.ndarray | Vectors -> integer codes (alias of `nearest_codeword`). |
| `vq_decode` | `ids`, `codebook` | np.ndarray | Integer codes -> codewords `(N, D)`: a table lookup. |
| `vector_quantize` | `z`, `codebook` | VQResult | Quantise every row of `z`: codes, codewords and the distance to the original vectors. |
| `train_codebook` | `X`, `size: int`, `rng=None`, `max_iter: int = 50` | np.ndarray | Fit a codebook with k-means (k-means++ start): `(size, D)` centres of the rows of `X`. |
| `commitment_loss` | `z`, `quantized` | float | `mean_n \|\|z_n - q(z_n)\|\|^2`: how far the encoder output is from the codeword it picked. The codeword is treated as a constant (stop-gradient): only the encoder is pulled towards it. |
| `vq_backward` | `grad_quantized`, `z`, `quantized`, `commitment_weight: float = 1.0` | np.ndarray | Gradient of the loss with respect to the encoder output `z`. Straight-through estimator: the gradient arriving at the quantised vectors (`grad_quantized`) is copied to `z` unchanged. To it is added the gradient of `commitment_weight * commitment_loss(z, quantized)` with the codewords held fixed, `commitment_weight * 2 (z - q) / N`. |
| `init_ema_state` | `codebook` | tuple[np.ndarray, np.ndarray] | Starting state `(count, total)` for `ema_update_codebook`: `count=1` and `total=codebook`. |
| `ema_update_codebook` | `codebook`, `ema_count`, `ema_total`, `z`, `ids`, `decay: float = 0.99`, `eps: float = 1e-08` | tuple[np.ndarray, np.ndarray, np.ndarray] | Move each codeword towards the running average of the vectors that chose it. `count_k <- decay * count_k + (1 - decay) * n_k` and `total_k <- decay * total_k + (1 - decay) * sum of the vectors assigned to k`; the new codeword is `total_k / count_k`. A codeword nobody chose keeps its position, because its count and total shrink by the same factor. Returns `(new_codebook, new_count, new_total)`; the inputs are not modified. |

#### Module `asrkit.codec.rvq`

Residual vector quantisation: quantise, subtract, and quantise what is left. `Q` codebooks of `K` entries store `Q * K` vectors but reach `K ** Q` points, and every stage adds `frame_rate * log2(K)` bit/s.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `RVQResult`, `rvq_encode`, `rvq_decode`, `rvq_commitment_loss`, `train_rvq_codebooks`, `rvq_capacity`, `sample_n_codebooks`. |

**Class `RVQResult`** (dataclass): Result of `rvq_encode`: `ids` `(N, Q)` one code per stage, `quantized` `(N, D)` sum of the chosen codewords, `inputs` `(Q, N, D)` what each stage quantised (the vector, then the residuals), `codewords` `(Q, N, D)` the codeword each stage chose, `errors` `(Q,)` mean distance to the original after each stage.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `rvq_encode` | `z`, `codebooks: Sequence`, `n_codebooks: int \| None = None` | RVQResult | Quantise the rows of `z` `(N, D)` (or one vector `(D,)`) with the first `n_codebooks` stages. |
| `rvq_decode` | `ids`, `codebooks: Sequence` | np.ndarray | Codes `(N, Q)` (or `(Q,)`) -> the sum of the chosen codewords, `(N, D)`. |
| `rvq_commitment_loss` | `result: RVQResult` | float | `sum over stages of mean_n \|\|z_c - q_c(z_c)\|\|^2` with `z_c` the input of stage `c`. Only the encoder is pulled towards the codewords (they are constants here). |
| `train_rvq_codebooks` | `X`, `n_codebooks: int`, `codebook_size: int`, `rng=None`, `max_iter: int = 50` | list[np.ndarray] | Fit the stages one after the other with k-means: stage `q` is trained on the residuals of stages `< q`. Returns a list of `n_codebooks` arrays `(codebook_size, D)`. |
| `rvq_capacity` | `codebook_sizes: Sequence[int]` | tuple[int, int] | `(stored_vectors, reachable_points)`: `sum(K_q)` and `prod(K_q)`. Two codebooks of 4 entries store 8 vectors but reach 16 points. |
| `sample_n_codebooks` | `rng`, `frame_rate: float`, `codebook_size: int`, `bandwidths_bps: Sequence[float]` | int | Draw a target bit rate uniformly from `bandwidths_bps` and return how many codebooks it uses. Training with a random number of stages makes one model work at every listed bit rate. Each bandwidth must be a multiple of the cost of one codebook (`frame_rate * log2(codebook_size)`). |

#### Module `asrkit.codec.losses`

Training objectives of a neural audio codec as functions of plain arrays: sample closeness, multi-scale mel-energy closeness, hinge adversarial losses, discriminator feature matching. Discriminator outputs are passed in as arrays; only the commitment term has a gradient (`vq_backward`).

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `time_domain_loss`, `mel_spectrogram`, `multiscale_spectral_loss`, `adversarial_generator_loss`, `discriminator_loss`, `feature_matching_loss`, `combine_losses`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `time_domain_loss` | `x`, `x_hat` | float | Mean absolute difference between the original and the reconstructed samples. |
| `mel_spectrogram` | `x`, `sample_rate: float`, `window: int`, `n_mels: int = 64`, `hop: int \| None = None` | np.ndarray | Mel-band energies `(T, n_mels)` with an analysis window of `window` samples (hop `window / 4`). A Hann window and `n_fft=window` are used; when the window is so short that some mel filters fall between two FFT bins, those filters are given the nearest bin (see `asrkit.features.mel_filterbank`). |
| `multiscale_spectral_loss` | `x`, `x_hat`, `sample_rate: float`, `window_exponents: Sequence[int] = range(5, 12)`, `n_mels: int = 64`, `alpha: float = 1.0` | float | Spectral distance averaged over window sizes `2 ** e` (default 32 ... 2048 samples, 7 scales). For each scale the mel-band energies `S` of the original and `S_hat` of the reconstruction are compared with `mean \|S - S_hat\| + alpha * mean (S - S_hat) ** 2`; the scales are then averaged. Several window sizes cover both fine timing (short windows) and fine frequency detail (long windows). |
| `adversarial_generator_loss` | `d_fake` | float | Hinge loss of the generator: `mean_k mean max(0, 1 - D_k(x_hat))`. `d_fake` is the discriminator's score(s) for reconstructions: one array, or a list with one array per discriminator. The loss is 0 once every score is at least 1 (judged "real"). |
| `discriminator_loss` | `d_real`, `d_fake` | float | Hinge loss of the discriminator: `mean_k [ mean max(0, 1 - D_k(x)) + mean max(0, 1 + D_k(x_hat)) ]`. Real audio should score at least `+1` and reconstructions at most `-1`. |
| `feature_matching_loss` | `features_real`, `features_fake`, `eps: float = 1e-08` | float | Distance between discriminator feature maps of the original and the reconstruction. `features_*[k][l]` is the array produced by layer `l` of discriminator `k`. Each layer contributes `mean \|real - fake\| / mean \|real\|` (a relative L1 distance) and the result is the mean over all layers of all discriminators. |
| `combine_losses` | `losses: Mapping[str, float]`, `weights: Mapping[str, float]` | float | Weighted sum `sum_name weights[name] * losses[name]`; every loss needs an explicit weight. |

#### Module `asrkit.codec.model`

A neural codec assembled from the encoder / decoder networks and a residual quantiser: `encode` gives integer codes `(T, Q)`, `decode` turns them back into a waveform.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `CodecConfig`, `NeuralCodec`. |

**Class `CodecConfig`** (frozen dataclass): `sample_rate` in Hz, the network shape `net`, entries per codebook, and number of codebooks. Validates its fields.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `sample_rate` | int | `24000` | Sample rate in Hz. |
| `net` | CodecNetConfig | `CodecNetConfig()` | Encoder / decoder network shape. |
| `codebook_size` | int | `1024` | Entries per codebook (at least 2). |
| `n_codebooks` | int | `8` | Number of residual stages. |

**Class `NeuralCodec`**: Encoder, residual quantiser and decoder, with the bit-rate bookkeeping. `NeuralCodec(cfg, seed)` draws random weights and codebooks; pass `encoder`, `decoder` and `codebooks` to use existing ones.

| Member | Parameters | Returns | Description |
|---|---|---|---|
| `__init__` | `cfg: CodecConfig = CodecConfig()`, `rng=0`, `encoder: dict \| None = None`, `decoder: dict \| None = None`, `codebooks: Sequence \| None = None` | None | Random weights and codebooks unless given; raises `ValueError` if the number of codebooks differs from `cfg.n_codebooks`. |
| `frame_rate` (property) | none | float | Latent frames per second. |
| `bit_rate` | `n_codebooks: int \| None = None` | float | Bits per second of the code stream for the given number of stages (default all). |
| `raw_bit_rate` (property) | none | float | Bits per second of 16-bit PCM at this sample rate. |
| `samples_per_frame` (property) | none | int | `prod(strides)`. |
| `latents` | `x` | np.ndarray | Encoder output `(T, dim)` before quantisation. |
| `encode` | `x`, `n_codebooks: int \| None = None` | np.ndarray | Waveform `(n,)` to integer codes `(ceil(n / prod(strides)), Q)`. |
| `decode` | `ids`, `n_samples: int \| None = None` | np.ndarray | Integer codes to waveform; `n_samples` trims the padding of the last frame. |
| `reconstruct` | `x`, `n_codebooks: int \| None = None` | np.ndarray | `decode(encode(x))` with the original length. |
| `fit_codebooks` | `waveforms: Sequence`, `rng=None`, `max_iter: int = 30` | None | Fit every codebook with k-means on the encoder outputs, stage by stage. |

#### Module `asrkit.codec.lm`

Prompted generation with a codec language model (the VALL-E design): an autoregressive model samples the first codebook from phonemes and a short acoustic prompt, a non-autoregressive model fills codebooks `2 ... Q` greedily, all frames in parallel. The networks are plain functions passed by the caller.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `select_prompt`, `ar_training_pair`, `NARExample`, `nar_training_example`, `sum_codebook_embeddings`, `codec_ar_generate`, `codec_nar_generate`, `codec_zero_shot_generate`. |

**Class `NARExample`** (NamedTuple): `NARExample(stage, previous, target)`: the 1-based codebook to predict, the known codebooks `(T, stage - 1)` and the target codes `(T,)`.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `select_prompt` | `codes`, `frame_rate: float`, `prompt_s: float = 3.0`, `rng=None` | tuple[np.ndarray, tuple[int, int]] | Cut a random `prompt_s`-second segment out of `codes` `(T, Q)`: `(prompt, (start, stop))`. This builds the acoustic prompt of a training example from the same utterance. When the utterance is shorter than the prompt, the whole utterance is returned. |
| `ar_training_pair` | `codes`, `sos: int`, `eos: int` | tuple[np.ndarray, np.ndarray] | Teacher-forcing pair for the autoregressive model: `(inputs, targets)` from the first codebook. `targets=c_1, ..., c_T, eos` and `inputs=sos, c_1, ..., c_T`: at every position the model sees the codes so far and must produce the next one, and finally the end token. Any prefix of an utterance thereby acts as the prompt for the rest. `sos` and `eos` must not be valid code ids. |
| `nar_training_example` | `codes`, `rng=None` | NARExample | Pick a random codebook `i` in `[2, Q]` and return its inputs and target for the parallel model. |
| `sum_codebook_embeddings` | `codes`, `tables: Sequence` | np.ndarray | Input vectors of the parallel model: add up the embeddings of the known codebooks. `codes` is `(T, P)` (`P` known codebooks) and `tables[q]` the embedding table `(K, D)` of codebook `q`; the result `(T, D)` is `sum_q tables[q][codes[:, q]]`. |
| `codec_ar_generate` | `ar_step_fn: Callable`, `phonemes: Sequence[int]`, `prompt_first_codes: Sequence[int]`, `eos: int`, `rng=None`, `max_len: int = 1500`, `temperature: float = 1.0`, `top_k: int \| None = None`, `top_p: float = 1.0` | np.ndarray | Sample first-codebook codes until `eos`. `ar_step_fn(phonemes, codes_so_far) -> log_probs` over the `K` codes plus `eos` (shape `(K + 1,)` with `eos=K` by convention); `codes_so_far` starts as the prompt's first-codebook codes and grows by one per step. Returns the generated codes only (prompt and `eos` excluded). |
| `codec_nar_generate` | `nar_step_fn: Callable`, `phonemes: Sequence[int]`, `prompt_codes`, `first_codes` | np.ndarray | Fill in codebooks `2 ... Q` greedily, one codebook at a time, all frames in parallel. `nar_step_fn(stage, phonemes, prompt_codes, previous)` returns log-probabilities `(T, K)` for the codebook `stage` (1-based) of every frame, given the full prompt `(T_p, Q)` and the already known codebooks `previous` `(T, stage - 1)`. `Q` is the number of codebooks of the prompt. Returns the complete codes `(T, Q)` of the generated speech. |
| `codec_zero_shot_generate` | `ar_step_fn: Callable`, `nar_step_fn: Callable`, `phonemes: Sequence[int]`, `prompt_phonemes: Sequence[int]`, `prompt_codes`, `eos: int`, `rng=None`, `max_len: int = 1500`, `temperature: float = 1.0`, `top_k: int \| None = None`, `top_p: float = 1.0` | np.ndarray | Say `phonemes` in the voice of `prompt_codes`: returns the codes `(T, Q)` of the new speech. The model is shown the prompt's phonemes followed by the new phonemes, plus the prompt's codes, and continues the codes: first codebook by sampling, the others by arg-max. Decode the result with the codec decoder to get a waveform (the prompt itself is not part of the output). |

---

### Sub-package `asrkit.evaluation`

Word/character error counts, alignment formatting, real-time factor, hallucination and repetition measures, grouped and aggregate statistics.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `inserted_runs`, `is_hallucination`, `hallucination_rate`, `compression_ratio`, `longest_repeat_run`, `rate_by_group`, `max_group_disparity`, `macro_average`, `weighted_average`, `relative_gap`, `ErrorCounts`, `edit_distance_alignment`, `wer_counts`, `wer`, `cer`, `corpus_wer`, `format_alignment`, `real_time_factor`. |

#### Module `asrkit.evaluation.wer`

Edit-distance word and character error metrics. WER = `(S + D + I) / N`; it can exceed 1.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `edit_distance_alignment` | `ref: Sequence`, `hyp: Sequence` | ErrorCounts | Minimum edit-distance alignment with a back-trace -> S, D, I counts and the edit script. |
| `wer_counts` | `reference: str`, `hypothesis: str` | ErrorCounts | Splits reference and hypothesis by whitespace, then returns minimum word-edit counts and the alignment. |
| `wer` | `reference: str`, `hypothesis: str` | float | Word error rate: substitutions plus deletions plus insertions divided by reference word count. |
| `cer` | `reference: str`, `hypothesis: str` | float | Character error rate, computed directly on the character sequences (including spaces). |
| `corpus_wer` | `references`, `hypotheses` | ErrorCounts | Corpus-level error counts: errors and reference words are summed over all utterances (not an average of per-utterance rates). `.rate` is the corpus WER. |
| `format_alignment` | `counts: ErrorCounts` | str | Two aligned lines (REF / HYP) with `*` marking deletions/insertions and errors upper-cased. |
| `real_time_factor` | `processing_seconds: float`, `audio_seconds: float` | float | Processing time divided by audio duration (< 1 means faster than real time). |

**Class `ErrorCounts`** (dataclass): Minimum-edit-distance counts and optional alignment script.

`ErrorCounts(substitutions, deletions, insertions, n_ref, ops)`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `substitutions` | int | required | Number of substituted reference tokens. |
| `deletions` | int | required | Number of deleted reference tokens. |
| `insertions` | int | required | Number of inserted hypothesis tokens. |
| `n_ref` | int | required | Number of reference tokens. |
| `ops` | list | `list()` | Alignment triples `(op, ref_token, hyp_token)`; op is `ok`, `sub`, `del` or `ins`. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `errors` | property | int | Total substitutions, deletions and insertions. |
| `rate` | property | float | Errors divided by `n_ref`; 0 for no reference tokens and no errors, infinity for insertions with no reference. |

#### Module `asrkit.evaluation.hallucination`

Word-level insertion and repetition heuristics for detecting unsupported or repeated recognizer output; the functions are approximations, not semantic judgments.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `inserted_runs`, `is_hallucination`, `hallucination_rate`, `compression_ratio`, `longest_repeat_run`, `rate_by_group`, `max_group_disparity`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `inserted_runs` | `reference: str`, `hypothesis: str` | list[list] | Runs of consecutive hypothesis words with no counterpart in the reference (alignment insertions). |
| `is_hallucination` | `reference: str`, `hypothesis: str`, `min_run: int = 3` | bool | `True` if the hypothesis contains an unsupported run of at least `min_run` words. On a silent segment (empty reference) any hypothesis of `min_run` words or more counts. |
| `hallucination_rate` | `references: Sequence[str]`, `hypotheses: Sequence[str]`, `min_run: int = 3` | float | Fraction of segments flagged by `is_hallucination`. |
| `compression_ratio` | `text: str` | float | `len(utf-8 bytes) / len(zlib-compressed bytes)`: high for looping, repetitive text. |
| `longest_repeat_run` | `tokens: Sequence`, `max_period: int = 8` | int | Longest stretch (in tokens) that repeats with a period of `1..max_period` tokens. `a b a b a b` has a run of 6 (period 2); a text without loops returns 1 (or 0 when empty). |
| `rate_by_group` | `flags: Sequence[bool]`, `groups: Sequence` | dict | Rate of `True` flags per group label, e.g. hallucination rate per speaker group. |
| `max_group_disparity` | `rates: Mapping` | float | Largest minus smallest group rate: 0 means the failure is spread evenly. |

#### Module `asrkit.evaluation.aggregate`

Combining error rates over several test sets.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `macro_average`, `weighted_average`, `relative_gap`. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `macro_average` | `scores: Mapping[str, float]` | float | Unweighted mean over test sets (each set counts once, whatever its size). |
| `weighted_average` | `scores: Mapping[str, float]`, `sizes: Mapping[str, float]` | float | Mean weighted by test-set size (`sizes` e.g. word counts); equals the pooled corpus rate for WER. |
| `relative_gap` | `a: float`, `b: float` | float | `(a - b) / b`: how much worse (positive) or better `a` is than the reference `b`. |

---

### Sub-package `asrkit.experiments`

Robustness sweeps that degrade audio and compare transcription errors across sample rates and quantization depths.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `downsample`, `requantize`, `degradation_sweep`, `DegradationResult`. |

#### Module `asrkit.experiments.degradation`

Robustness sweeps: degrade a recording, re-run an ASR system, recompute WER.

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `downsample` | `x`, `fs: int`, `new_fs: int`, `back_to_fs: bool = True` | tuple[np.ndarray, int] | Band-limit to `new_fs` (16k -> 8k -> 4k). With `back_to_fs` the signal is brought back to `fs` so a 16 kHz ASR still accepts it - the high frequencies stay gone. |
| `requantize` | `x`, `bits: int` | np.ndarray | Re-quantise to fewer bits (16 -> 8 -> 4). |
| `degradation_sweep` | `x`, `fs: int`, `reference: str`, `transcribe: Callable[[np.ndarray, int], str]`, `sample_rates: Sequence[int] = (16000, 8000, 4000)`, `bit_depths: Sequence[int] = (16, 8, 4)` | list[DegradationResult] | Run the ASR on every degraded version and recompute WER. |

**Class `DegradationResult`** (dataclass): One result of a sample-rate or bit-depth robustness experiment.

`DegradationResult(kind, setting, wer, hypothesis)`.

| Attribute | Type | Description |
|---|---|---|
| `kind` | str | `"sampling_rate"` or `"bit_depth"`. |
| `setting` | int | Sample rate in Hz or number of quantization bits. |
| `wer` | float | WER of the degraded audio. |
| `hypothesis` | str | Recognizer's resulting transcript. |

---

### Sub-package `asrkit.linguistics`

Phonetic information, syllables and pronunciation lexica.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `Phone`, `PHONES`, `Syllable`, `parse_syllable`, `count_syllables`, `is_vowel`, `is_voiced`, `Lexicon`. |

#### Module `asrkit.linguistics.phonetics`

Phones and syllables: vowel/consonant and voicing lookup, syllable = onset + nucleus + coda.

| Global variable | Type | Description |
|---|---|---|
| `PHONES` | dict[str, Phone] | Built-in mapping from phonetic symbols to immutable `Phone` records. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `is_vowel` | `symbol: str` | bool | Looks up the phone in `PHONES` and tests its vowel flag. |
| `is_voiced` | `symbol: str` | bool | Voiced sounds have an F0 (vocal folds vibrate); voiceless ones (/s/, /p/) do not. |
| `parse_syllable` | `phones`, `syllabic: set[str] \| None = None` | Syllable | Split one syllable's phones around its single nucleus (the first vowel). `syllabic` lists consonants that may serve as nucleus (e.g. the /n/ of "button"). |
| `count_syllables` | `phones` | int | One syllable per vowel nucleus. |

**Class `Phone`** (frozen dataclass): Immutable phonetic symbol and its vowel/voicing/manner descriptors.

`Phone(symbol, is_vowel, voiced, manner)`.

| Attribute | Type | Description |
|---|---|---|
| `symbol` | str | Phonetic symbol. |
| `is_vowel` | bool | Whether the symbol denotes a vowel. |
| `voiced` | bool | Whether the phone is voiced. |
| `manner` | str | Manner of articulation (vowel, plosive, fricative, nasal, liquid or glide). |

**Class `Syllable`** (frozen dataclass): Immutable syllable split into onset, nucleus and coda.

`Syllable(onset, nucleus, coda)`.

| Attribute | Type | Description |
|---|---|---|
| `onset` | tuple[str, ...] | Phones before the syllable nucleus. |
| `nucleus` | str | Syllabic nucleus symbol. |
| `coda` | tuple[str, ...] | Phones following the nucleus. |

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `rime` | property | tuple[str, ...] | Nucleus + coda. |
| `phones` | property | tuple[str, ...] | All syllable phones in order: onset, nucleus and coda. |

#### Module `asrkit.linguistics.lexicon`

Pronunciation lexicon: word -> phone sequence (used to build sentence HMMs for alignment).

**Class `Lexicon`**: Pronunciation dictionary supporting multiple phone sequences per word.

`Lexicon(entries: Mapping[str, list[str]] | None = None)`.

The pronunciation map is maintained internally; use the public methods below to add and retrieve entries.

| Method | Parameters | Returns | Description |
|---|---|---|---|
| `add` | `word: str`, `phones: Iterable[str]` | None | Adds a phone-sequence variant to a word. |
| `__contains__` | `word: str` | bool | Whether the word has an entry. |
| `__len__` | none | int | Number of distinct words. |
| `words` | none | list[str] | Returns sorted vocabulary words. |
| `pronunciations` | `word: str` | list[list[str]] | Returns copies of a word's pronunciation variants; unknown words raise `KeyError`. |
| `phones` | `word: str`, `variant: int = 0` | list[str] | Phones of one pronunciation of `word` (default: the first). |
| `phone_set` | none | list[str] | Sorted distinct phones appearing in the lexicon. |
| `sentence_phones` | `words: Iterable[str]` | list[str] | Concatenate the first pronunciation of every word. |
| `from_file` | `path`, `comment_prefixes: tuple[str, ...] = (";;;", "#")`, `encoding: str = "utf-8"` (classmethod) | Lexicon | Read a pronunciation dictionary: one `word phone phone ...` entry per line (CMUdict / Kaldi `lexicon.txt` style). `WORD(2)` style variant suffixes are accepted. |

---

### Sub-package `asrkit.utils`

Numerically stable log-domain operations and direct WAV format helpers.

| Global variable | Type | Description |
|---|---|---|
| `__all__` | list[str] | Public names: `NEG_INF`, `best_path_share`, `log_normalize`, `logsumexp`, `normalize_rows`, `safe_log`. |

#### Module `asrkit.utils.logmath`

Numerically safe log-domain arithmetic.

| Global variable | Type | Description |
|---|---|---|
| `NEG_INF` | float | `-np.inf`: log of zero; impossible event. |

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `safe_log` | `x` | float or np.ndarray | `log(x)` with `log(0) = -inf` and no warnings. |
| `logsumexp` | `a`, `axis=None`, `keepdims=False` | float or np.ndarray | Stable `log(sum(exp(a)))`. Subtracts the largest term before exponentiating so nothing underflows. If every term is `-inf` the result is `-inf` (not NaN). |
| `log_normalize` | `log_p`, `axis=-1` | np.ndarray | Normalise log-weights so that `exp` of them sums to 1 along `axis`. |
| `normalize_rows` | `M`, `axis=-1` | np.ndarray | Divide by the sum along `axis` (rows that sum to 0 are left as 0). |
| `best_path_share` | `log_total`, `log_best` | float | Share of the total probability that the single best path carries: `exp(log_best - log_total)`. `log_total` is the log of the sum over all paths (forward score) and `log_best` the log of the largest single path (Viterbi score), so the result lies in `[0, 1]`: `1` means one path explains everything, small values mean the probability is spread over many paths. |

#### Module `asrkit.utils.io`

Reading and writing WAV files as float arrays in [-1, 1].

| Function | Parameters | Returns | Description |
|---|---|---|---|
| `load_wav` | `path`, `target_fs: int \| None = None`, `mono: bool = True` | tuple[np.ndarray, int] | Load a WAV file -> `(samples float64 in [-1,1], sample_rate)`. `target_fs` resamples (e.g. 44.1/48 kHz recordings -> 16 kHz for ASR). |
| `save_wav` | `path`, `x`, `fs: int`, `bits: int = 16` | None | Save float samples in [-1, 1] as a PCM WAV file (16- or 32-bit). |

---

## Public API quick reference

The top-level package re-exports the following names for application use:

```python
from asrkit import (
    FrontEnd,
    FrontEndConfig,
    HMM,
    DiscreteHMM,
    forward,
    viterbi,
    forward_backward,
    DiagonalGMM,
    GMMHMM,
    IsolatedWordRecognizer,
    wer,
    __version__,
)
```

Typical audio feature extraction and CTC decoding usage:

```python
import numpy as np
from asrkit import FrontEnd, wer
from asrkit.audio import load_audio, trim_silence
from asrkit.decoding import ctc_greedy_decode
from asrkit.text import CharTokenizer

x, fs = load_audio("speech.wav", target_fs=16000)
x, _ = trim_silence(x, fs)
features = FrontEnd(sample_rate=fs).log_mel(x)

# Example CTC frame outputs: a blank and two labels.
tokenizer = CharTokenizer.build(["ab"], unk=False)
log_probs = np.log(np.array([[0.1, 0.8, 0.1],
                             [0.1, 0.1, 0.8]]))
hypothesis = tokenizer.decode(ctc_greedy_decode(log_probs))
error_rate = wer("ab", hypothesis)
```

The reference above describes the symbols and signatures implemented under `asrkit/`. Private names beginning with `_` are implementation details and are not part of the public API reference, except public Python protocol methods such as `__len__` and module metadata `__all__`, `__version__`.


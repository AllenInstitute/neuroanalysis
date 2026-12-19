# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases before 0.0.8 predate this file; see the commit history for those.

## [Unreleased]

## [0.0.9] - 2026-12-18

### Added

- Stimuli take named inputs: a class declares `_inputs`, and each input is a
  Stimulus attribute that is evaluated on its own trace, saved under `inputs`
  and compared by `==`.
- New stimuli: `Noise` (white, pink, brown, blue or violet; seeded, and the seed
  is saved), `Pwm` (duty cycle taken from a `duty` input) and `Filter`
  (bessel, butterworth or gaussian lowpass of an `input`).
- Saved stimulus states carry `schema_version` (`STIMULUS_SCHEMA_VERSION = 1`)
  on the root. `Stimulus.load` accepts unversioned states and rejects newer
  versions.
- `Stimulus.state_from_args(args, inputs=None, items=())` returns the state that
  `cls(**args).save()` would, without running the constructor's validation, so
  an editor can save parameters that are invalid mid-edit.
- `neuroanalysis.data.loaders.acq4_stimulus` turns acq4's legacy
  pulse/pulseTrain stimulus generator items into stimuli
  (`legacy_item_stimulus`, `legacy_item_args`, `LegacyStateError`), and
  `prepend_holding` records a holding level as `Offset(description='holding')`.
  It imports nothing from acq4; acq4 uses it.

### Changed

- `SquarePulseTrain` requires `interval >= pulse_duration` only when it has more
  than one pulse, and accepts any integral `n_pulses`.
- The acq4 loader loads the `Stimulus` that a recording saved. For older
  recordings it rebuilds pulse/pulseTrain items from the legacy generator state,
  including each trial's sequence values and the recorded holding level. Items
  carry no units; the root stimulus does. Missing legacy parameters take the old
  generator's defaults.

### Fixed

- `Ramp` saved a nonexistent `initial_amplitude` and applied its slope per
  sample instead of per second. `Sine` did not save its offset.
- Stimulus classes nested more than one level deep can be loaded, and any
  class with child items loads.
- Regions that run past the end of a trace include the last sample, and regions
  entirely past the end change nothing.
- The `Sine` and `Chirp` Nyquist checks use whichever timebase is evaluated.
- A `Chirp` whose start and end frequencies are equal no longer evaluates to NaN.
- `LazyLoadStimulus` saves as a plain `Stimulus`, does not repeat an empty load,
  and still loads when items were added before loading.
- `==` returns `NotImplemented` for non-stimuli and compares list and array
  attributes without raising. Child add and remove match items by identity.
  `total_duration` includes child items.
- Saved states convert numpy arrays, numpy scalars and tuples to JSON types.
- The acq4 loader no longer calls the nonexistent `PatchEPhys.getStimParams`.

## [0.0.8] - 2026-11-04

### Added

- `PatchClampTestPulse.label_text()` returns the HTML analysis summary that
  `label_for_plot()` renders, so callers can display it outside a pyqtgraph plot.
- Stimulus constructors validate their arguments instead of silently building
  nonsense: `SquarePulse`, `Ramp` and `Sine` reject negative durations, `Sine`
  rejects non-positive frequencies, and `SquarePulseTrain` rejects non-integer or
  non-positive `n_pulses` and intervals shorter than the pulse duration.

### Changed

- `SquarePulseSeries` raises `ValueError` rather than tripping an `assert` when
  `pulse_times`, `pulse_durations` and `amplitudes` differ in length, so the
  check survives `python -O`.
- `requires-python` declares the actual floor of 3.10.
- `neuron` is no longer a base dependency; it is available through the
  `neuron_sim` and `test` extras. The `test` extra also declares `lmfit`.

### Fixed

- `H5BackedTestPulseStack.at_time()` raised `AttributeError` on every call by
  guarding on a `_readable` attribute the class never sets. The guard is gone.
- Fitting a PSP no longer requires pyqtgraph. `fit_psp()` falls back to a no-op
  profiler when pyqtgraph — or a Qt binding for it — is unavailable.
- Test pulse capacitance is reported as NaN instead of raising
  `ZeroDivisionError` when input or access resistance is non-positive.
- NumPy 2 compatibility: event detection uses `scipy.integrate.trapezoid` in
  place of the removed `np.trapz`, and `searchfit` uses `np.prod` in place of
  the removed `np.product`.

### Development

- CI runs the test suite on Python 3.10 through 3.14, on every push and pull
  request.
- The PSP fitting tests are skipped and the test pulse noise cases are xfailed
  pending regenerated baselines.

[Unreleased]: https://github.com/AllenInstitute/neuroanalysis/compare/0.0.9...HEAD
[0.0.9]: https://github.com/AllenInstitute/neuroanalysis/releases/tag/0.0.9
[0.0.8]: https://github.com/AllenInstitute/neuroanalysis/releases/tag/0.0.8

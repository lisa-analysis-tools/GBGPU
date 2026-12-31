# Changelog

What changed for users of `gbgpu`, newest first. Add a line under "Unreleased" in the pull request
that makes the change. Write what a user will notice, not how it was done. The number in brackets is
the pull request or issue. The names are those of the people outside the core team whose change it
is, as on GitHub.

## Unreleased: 2.0.0

### In short

Version 1.2 had fast waveforms of galactic binaries in the frequency domain, and their likelihood.
Version 2.0 adds likelihoods in the wavelet (WDM) domain that are fast enough for a global fit,
F-statistics, and many data sets and noise curves in one call.

### Before you upgrade

- **Python 3.12 or newer** is required.
- **`GBGPU` needs orbits:** `GBGPU(orbits=EqualArmlengthOrbits())`, from `lisatools.detector`. It used
  to make them itself. To save memory, call `orbits.configure(dt=600.0)` first.
- **`get_ll` has other arguments.** The parameters have one row for each binary, not one column. The
  data are given as data minus template. The noise is the inverse of the spectral density. The
  documentation of the method has the shapes.
- **`information_matrix` has other arguments too:** parameters with one row for each binary, and the
  inverse noise as an array.
- **`phase_marginalize` is now `phase_maximize`.** That is what it does: it takes the best phase.
- **If you wrote your own waveform class,** the hook `add_to_argS` is now `add_to_phasing`.
- **Upgrade the whole family together.** The compiled modules moved to nanobind. gpubackendtools,
  lisaanalysistools and BBHx have to come from the same generation of releases.

### Added

- `gbgpu.gbcomps.GBWDMComputations`: likelihood, swaps, templates and F-statistic in the wavelet
  domain, on the CPU and on GPUs.
- `gbgpu.gblookupcomputations.GBLookupWDMComputations`: the same from a table of precomputed wavelet
  coefficients, which is much faster.
- `gbgpu.gbsignalhetcomputations.GBSignalHetComputations`: heterodyned likelihoods around a reference
  for each source.
- `gbgpu.gbcomps.GBFDComputations`: likelihood and templates in the frequency domain without an
  approximation of the orbits.
- `get_fstat_ll`: the F-statistic in the frequency domain, with the parameters of its maximum.
- `get_ll`, `generate_global_template` and `information_matrix` take the channels X, Y, Z with their
  full noise matrix, second-generation TDI, and a window. (`coen-rondeel`)
- `t0`: a start time for the observation. Orbits of simulated data can be used.
- `flip_ref_phase=True` for the phase convention of the LISA Data Challenges and of JaxGB. The
  documentation explains the two. (`coen-rondeel`, #32)
- The tutorial `examples/fast_likelihood_tutorial.ipynb`. The first tutorial,
  `examples/GBGPU_tutorial.ipynb`, is new too: it runs again, and a test runs its cells.
- Backends for CUDA 13.

### Changed

- The kernels for the table, the signal heterodyne and the response are faster. (#41, `asasli`)
- `gbgpu.has_backend` answers for `"cuda"` and `"gpu"`, and `gbgpu.get_first_backend` takes a list.
- The constants come from `lisaconstants` 2.0.2. Waveforms change in the last digits.

### Removed

- `gbgpu.utils.config`, which could not be imported, `gbgpu.utils.citations`, and the exception classes
  for files and configurations. Nothing used them.

### Fixed

- `third_body_factors` stopped at an undefined name. It works again, and leaves your arrays as they
  are. Two formulas now follow the paper it cites, so its numbers can differ from those of the first
  versions: Kepler's law has the mass of all three bodies, and the angle `varpi` is in the right
  quadrant.
- `inject_signal` counts the start time when it checks that the orbits cover the observation.
- Results on a GPU come back to the host when they should, and wrong extra arguments raise an error.
  (from #40, `asasli`)
- Errors of cuFFT on a GPU raise in Python. They ended the program.

### For users of a development version

- The phase of a third body in `GBGPUThirdBody`, and any phase that your own class adds in
  `add_to_phasing`, had the wrong sign. Only the development version had this error. The published 1.2.4,
  where the hook was `add_to_argS`, is right.
- `GBFDComputations.get_swap_ll_grad_fd` and `GBGPU.get_chi_sqared` are gone. The second never worked.
- `GBGPU(orbits=...)` works without `force_backend` again.

### Known issues

The page "Open TODOs" of the documentation has what is not settled.

## 1.2.4 and earlier

See the [tags](https://github.com/lisa-analysis-tools/GBGPU/tags).

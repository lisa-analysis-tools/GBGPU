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
  to make them itself. To save memory, write `EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False)`.
- **`get_ll` has other arguments.** The parameters have one row for each binary, not one column. The
  data are given as data minus template. The noise is a noise matrix of lisatools, for example
  `AE1SensitivityMatrix`, or an array with the inverse of the spectral density, and the argument is called
  `inverse_psd`. An array with the density itself is refused. The documentation of the method has the shapes.
- **`information_matrix` has other arguments too:** parameters with one row for each binary, and the
  noise as in `get_ll`.
- **`phase_marginalize` is now `phase_maximize`.** That is what it does: it takes the best phase.
- **`GBGPU` makes another waveform.** It uses the exact response of lisatools now: moving spacecraft, unequal
  arms, and an amplitude that grows with the frequency. Before, it took the three arms as equally long. The start
  and the end of the observation are treated exactly too, and that is most of the difference: the waveforms of
  version 1.2 are wrong by 0.1 to 4 per cent of the power of the signal, the new ones by 0.003 per cent at most, on
  the same frequencies. If you compare with stored numbers, expect them to change.
- **Templates are longer** when you do not give `N`: at least 256 points. Ask `gb.N` for the number.
- **If you wrote your own waveform class,** the hook `add_to_argS` is now `add_to_phasing`. It gets the phase and the
  time at the Sun, with the shape `(num_bin, 1, number of times)`. `shift_frequency` is not called any more: the
  response takes the frequency from the phase.
- **Upgrade the whole family together.** The compiled modules moved to nanobind. gpubackendtools,
  lisaanalysistools and BBHx have to come from the same generation of releases.

### Added

- `gbgpu.gbcomps.GBWDMComputations`: likelihood, swaps, templates and F-statistic in the wavelet
  domain, on the CPU and on GPUs.
- `gbgpu.gblookupcomputations.GBLookupWDMComputations`: the same from a table of precomputed wavelet
  coefficients, which is much faster.
- `gbgpu.gbsignalhetcomputations.GBSignalHetComputations`: heterodyned likelihoods around a reference
  for each source.
- `gbgpu.gbcomps.GBFDComputations`: likelihood and templates in the frequency domain with fast kernels.
- `get_fstat_ll`: the F-statistic in the frequency domain, with the parameters of its maximum.
- `get_ll`, `generate_global_template` and `information_matrix` take the channels X, Y, Z with their
  full noise matrix, second-generation TDI, and a window. (`coen-rondeel`)
- `t0`: a start time for the observation. Orbits of simulated data can be used.
- `flip_ref_phase=True` for the phase convention of the LISA Data Challenges and of JaxGB. The
  documentation explains the two. (`coen-rondeel`, #32)
- The tutorial `examples/fast_likelihood_tutorial.ipynb`, which compares the fast likelihoods with the
  direct way. The first tutorial, `examples/GBGPU_tutorial.ipynb`, is new too: it runs again, and a test
  runs its cells. The README is new.
- Backends for CUDA 13.
- A backend for JAX: `GBWDMComputations(..., force_backend="jax")`. It has the likelihood, swaps and templates in the
  wavelet domain with the numbers of the C++ code, and two new methods, `get_ll_grad_wdm` and `hessian_wdm`: the
  gradient and the second derivatives of the log-likelihood by automatic differentiation. The page on JAX in the
  documentation has an example. `import gbgpu` does not load JAX.

### Changed

- The kernels for the table, the signal heterodyne and the response are faster. (#41, `asasli`)
- The F-statistic on a grid takes two thirds of the time on a CPU. The results differ by rounding.
- `gbgpu.has_backend` answers for `"cuda"` and `"gpu"`, and `gbgpu.get_first_backend` takes a list.
- Errors say what to do when the orbits, `d_d` or a column of the parameters are missing, and when `T` is not in
  seconds. The documentation of `get_ll` has an example.
- The constants come from `lisaconstants` 2.0.2. Waveforms change in the last digits.
- If the installed lisatools has other C++ headers than those of the build, an error says so. It gave
  wrong numbers or a crash. (#49)

### Removed

- The FastGB kernels in C++ and CUDA, and with them the only use of NVIDIA's cuFFTDx. A build for a GPU downloads
  nothing any more. All methods of `GBGPU` run without them, on the CPU and on a GPU. `use_c_implementation` has no
  effect; it goes in 2.3.
- `gbgpu.utils.config`, which could not be imported, `gbgpu.utils.citations`, and the exception classes
  for files and configurations. Nothing used them.

### Fixed

- `third_body_factors` stopped at an undefined name. It works again, and leaves your arrays as they
  are. Two formulas now follow the paper it cites, so its numbers can differ from those of the first
  versions: Kepler's law has the mass of all three bodies, and the angle `varpi` is in the right
  quadrant.
- `GBGPUThirdBody.get_f_derivatives` works. It stopped with an error, or gave wrong numbers. `T2` is in years, as in
  `run_wave`.
- `GBGPUThirdBody.get_aLOS` gives the exact acceleration when you do not give a step. Its default step was so small that
  the result was rounding noise.
- `inject_signal` counts the start time when it checks that the orbits cover the observation.
- Results on a GPU come back to the host when they should, and wrong extra arguments raise an error.
  (from #40, `asasli`)
- Errors of cuFFT on a GPU raise in Python. They ended the program.

### For users of a development version

- The phase of a third body in `GBGPUThirdBody`, and any phase that your own class adds in
  `add_to_phasing`, had the wrong sign. Only the development version had this error. The published 1.2.4,
  where the hook was `add_to_argS`, is right.
- The templates and likelihoods of `GBFDComputations` have the abrupt start and end of the data in closed form, as
  `run_wave` has. Before, they were wrong by up to 0.3 per cent of the power with 1024 points. With a taper or an edge
  cut nothing changes.
- `GBFDComputations.get_swap_ll_grad_fd` and `GBGPU.get_chi_sqared` are gone. The second never worked.
- `GBGPU(orbits=...)` works without `force_backend` again.
- The build option `GBGPU_WITH_SHAREDMEM` has no effect, and `backend.sharedmem` is gone.
- `information_matrix` compares the steps of a binary on the same frequency bins. Before, a step across the middle
  between two bins gave a wrong derivative. A step that drowns in rounding is made larger.
- `get_ll` and `swap_likelihood_difference` count the rows of the data over all GPUs, and `swap_likelihood_difference`
  runs on the CPU too.

### Known issues

The page "Open TODOs" of the documentation has what is not settled.

## 1.2.4 and earlier

See the [tags](https://github.com/lisa-analysis-tools/GBGPU/tags).

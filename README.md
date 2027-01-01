# GBGPU

[![Documentation](https://img.shields.io/badge/docs-gbgpu-brightgreen)](https://lisa-analysis-tools.github.io/GBGPU/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6500433.svg)](https://doi.org/10.5281/zenodo.6500433)

`gbgpu` computes what LISA, the space-based gravitational-wave detector, measures from *galactic binaries*: pairs of
white dwarfs or other compact stars in our galaxy. It makes the signals of thousands of binaries in one call, and it
has fast likelihoods for measuring their parameters. It runs on a CPU and on NVIDIA GPUs.

```python
import numpy as np
from gbgpu.gbgpu import GBGPU
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")
# amplitude, frequency (Hz), its first and second derivative,
# phase, inclination, polarisation, ecliptic longitude and latitude
gb.run_wave(1e-22, 4e-3, 1.7e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3, T=3.15e7, dt=10.0)
# the noise of LISA, with that of all the other galactic binaries in one year of data
noise = get_sensitivity(gb.freqs[0], sens_fn="A1TDISens", stochastic_params=(3.15e7,))
snr = np.sqrt(4 * gb.df * np.sum((abs(gb.A[0]) ** 2 + abs(gb.E[0]) ** 2) / noise))
print(f"signal-to-noise ratio: {snr:.0f}")
```

This prints 97, and needs 1 GB of memory.

## The packages

`gbgpu` is one of a family for the analysis of data from LISA. Most people install
`lisaanalysistools` with a few extras and get the others with it.

| Package | Import | What it is for | Install it yourself? |
|---|---|---|---|
| [lisaanalysistools](https://lisa-analysis-tools.github.io/lisa-analysis-tools/) | `lisatools` | detector, noise, signals, likelihoods, global fit | **yes** |
| **gbgpu** (this one) | `gbgpu` | waveforms of galactic binaries | comes with the extra `gb` |
| [bbhx](https://lisa-analysis-tools.github.io/BBHx/) | `bbhx` | waveforms of black hole binaries | comes with the extra `mbhb` |
| [eryn](https://lisa-analysis-tools.github.io/Eryn/) | `eryn` | the sampler: tempering, changing numbers of sources | comes along. Useful on its own, also outside LISA |
| [gpubackendtools](https://lisa-analysis-tools.github.io/GPUBackendTools/) | `gpubackendtools` | the CPU and GPU code that all of them share | comes along |
| [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) | `few` | waveforms of extreme mass-ratio inspirals; a separate project | only for EMRIs |
| [LATW](https://github.com/lisa-analysis-tools/LATW) | | the tutorials, as notebooks | to work through them |

## Install

Version 2.0, which this page describes, is not on PyPI yet. Until then, install the whole family from source, on Linux
or macOS, in a new folder. You need [conda](https://conda-forge.org/download/):

```sh
conda create -n lisatools -c conda-forge --override-channels \
    python=3.12 cxx-compiler fortran-compiler cmake ninja pkgconfig \
    conda-forge/label/lapack_rc::liblapacke
conda activate lisatools
git clone -b dev https://github.com/lisa-analysis-tools/lisa-analysis-tools.git LISAanalysistools
bash LISAanalysistools/install.sh
```

This takes some minutes. [Install](https://lisa-analysis-tools.github.io/lisa-analysis-tools/start/install.html) in the
documentation of `lisatools` has the rest: Windows, small laptops, and the coming beta for pip and uv.

`pip install gbgpu` gives you the older version 1.2. Many of its methods take other arguments, and its waveforms are
less accurate: see the
[changelog](https://github.com/lisa-analysis-tools/GBGPU/blob/dev/CHANGELOG.md).

**On a GPU** from NVIDIA, on Linux, `install.sh` compiles the code for it when it finds the compiler `nvcc`. You also
need CuPy for your version of CUDA, for example `pip install cupy-cuda12x`. Then ask for it with
`force_backend="cuda12x"` or `"cuda13x"` where the examples have `"cpu"`. If something is missing, this says what:

<!-- not run: needs a GPU -->
```python
import gbgpu

gbgpu.get_backend("cuda12x")
```

## Learn

- [First tutorial](https://github.com/lisa-analysis-tools/GBGPU/blob/dev/examples/GBGPU_tutorial.ipynb): the signal of
  one binary and of thousands, how well LISA measures it, and a third body that pulls on it.
- [Fast likelihoods](https://github.com/lisa-analysis-tools/GBGPU/blob/dev/examples/fast_likelihood_tutorial.ipynb): for
  a sampler that needs millions of them.
- [Documentation](https://lisa-analysis-tools.github.io/GBGPU/): all classes and functions.
- [Tutorials of the family](https://github.com/lisa-analysis-tools/LATW/tree/dev/tutorials): the workshop notebooks.

## Get help, and help

Questions, bugs and ideas: open an [issue](https://github.com/lisa-analysis-tools/GBGPU/issues).
Pull requests go to the branch `dev`.

## Cite

Please cite the software on [Zenodo](https://doi.org/10.5281/zenodo.6500433),
[Katz et al. 2022](https://arxiv.org/abs/2205.03461), for which it was made, and the papers behind the parts that you
use: [Cornish and Littenberg 2007](https://arxiv.org/abs/0704.1808) for the fast waveforms, and
[Robson et al. 2018](https://arxiv.org/abs/1806.00500) for the third body. `print(gb.citation)` gives the last two and
the software as BibTeX.

## Change the code

`install.sh` puts the package next to the others, in the folder `GBGPU`, and installs a link to it. A change in a
Python file is active the next time you start Python. After a change in a C++ or CUDA file, compile the package again,
in its folder:

```sh
export PIP_CONSTRAINT="path/to/LISAanalysistools/constraints/sprint.txt"
pip install --no-build-isolation -e . \
    --config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG
```

The constraint file keeps `nanobind` at one version in all packages. Further options go in the same way, each with
`--config-settings=cmake.define.NAME=VALUE`:

| Option | Meaning |
|---|---|
| `GBGPU_WITH_GPU` | `AUTO` (default) compiles the code for the GPU if the CUDA compiler `nvcc` is there; `ON`, `OFF`; `ONLY` leaves out the CPU |
| `GBGPU_CUDA_ARCH` | the kinds of GPU, default `80;90`. Older GPUs need `70` or `75` |
| `GBT_LAPACKE_DETECT_WITH` | how to find the library LAPACKE: `AUTO`, `PKGCONFIG`, `CMAKE`, or `DISABLE` |
| `GBT_LAPACKE_FETCH` | `ON` or `AUTO`: download and compile LAPACKE if it is not found |

The tests are in `tests/`: `python -m unittest discover`. Those for a GPU are skipped without one. The documentation is
in `docs/source/`. To build it, install `pandoc`, then:

```sh
pip install -e '.[doc]' --no-build-isolation
sphinx-build -M html docs/source docs/build --define nbsphinx_execute=never
```

## Contributors

Michael Katz (author), Travis Robson, Neil Cornish, Tyson Littenberg, Stas Babak, Mathieu Dubois, Maxime Pigou, and
[others](https://github.com/lisa-analysis-tools/GBGPU/graphs/contributors). The method of the fast waveforms is that of
`FastGB`, by Neil Cornish, Tyson Littenberg, Travis Robson and Stas Babak.

## License

Apache License 2.0, see [LICENSE](https://github.com/lisa-analysis-tools/GBGPU/blob/dev/LICENSE).

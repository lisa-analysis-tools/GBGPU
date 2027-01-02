"""Functions in the wavelet domain for galactic binaries, in JAX.

* :func:`gb_wdm_het_get_ll_jax`, :func:`gb_wdm_het_swap_ll_jax`, :func:`gb_wdm_het_fill_global_jax`, and in
  :mod:`gbgpu.jax.wdm.heterodyne_kernels` their derivatives: the chunked heterodyne. They are the functions of
  :mod:`lisatools.jax.wdm.chunked_het`, for any source, under the names that they had here.
* :func:`fast_wdm_inner_heterodyne_jax`, :func:`gb_chunk_fd_to_wdm_jax`, :data:`ALPHA_AUTO`: its steps
  (:mod:`lisatools.jax.wdm.fast_inner_heterodyne`).
* :func:`gb_wdm_get_ll_jax`, :func:`gb_wdm_fill_global_jax`, :func:`gb_wdm_swap_ll_jax`: the direct path, which
  has no C++ counterpart any more.

Not imported here: :mod:`gbgpu.jax.wdm.computation_group`, the class of the backend, and
:mod:`gbgpu.jax.wdm.signal_het_kernels`.
"""
from __future__ import annotations

from .kernels import (
    gb_wdm_get_ll_jax,
    gb_wdm_fill_global_jax,
    gb_wdm_swap_ll_jax,
)
from .heterodyne_kernels import (
    gb_wdm_het_get_ll_jax,
    gb_wdm_het_fill_global_jax,
    gb_wdm_het_swap_ll_jax,
)
from .fast_inner_heterodyne import (
    ALPHA_AUTO,
    fast_wdm_inner_heterodyne_jax,
    gb_chunk_fd_to_wdm_jax,
)

__all__ = [
    "gb_wdm_get_ll_jax",
    "gb_wdm_fill_global_jax",
    "gb_wdm_swap_ll_jax",
    "gb_wdm_het_get_ll_jax",
    "gb_wdm_het_fill_global_jax",
    "gb_wdm_het_swap_ll_jax",
    "fast_wdm_inner_heterodyne_jax",
    "gb_chunk_fd_to_wdm_jax",
    "ALPHA_AUTO",
]

"""The steps for one chunk of the chunked heterodyne, which are the same for every source.

They are in :mod:`lisatools.jax.wdm.fast_inner_heterodyne`, as their C++ counterparts are in
lisatools. The names of this module stay importable from here.
"""
from __future__ import annotations

from lisatools.jax.wdm.fast_inner_heterodyne import (  # noqa: F401
    ALPHA_AUTO,
    ALPHA_HET_NARROW,
    ALPHA_HET_WIDE,
    ALPHA_TD,
    _resolve_alpha,
    _tukey_window,
    chunk_fd_to_wdm_jax as gb_chunk_fd_to_wdm_jax,
    fast_wdm_inner_heterodyne_jax,
)

__all__ = [
    "ALPHA_TD", "ALPHA_HET_WIDE", "ALPHA_HET_NARROW", "ALPHA_AUTO",
    "fast_wdm_inner_heterodyne_jax",
    "gb_chunk_fd_to_wdm_jax",
]

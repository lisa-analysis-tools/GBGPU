"""The chunked-heterodyne likelihood functions under their names for galactic binaries.

They work for any source, and are in :mod:`lisatools.jax.wdm.chunked_het`, as the C++ kernels are in
lisatools. Give them the source of this package, :class:`gbgpu.jax.sources.ucb.JaxUCBSource`. The
arguments are explained at :func:`lisatools.jax.wdm.chunked_het.wdm_het_get_ll_jax`.

Most users want :class:`gbgpu.gbcomps.GBWDMComputations` with ``force_backend="jax"`` instead, which
makes the arguments.
"""
from __future__ import annotations

from lisatools.jax.wdm.chunked_het import (  # noqa: F401
    TDI_AE,
    TDI_AET,
    TDI_XYZ,
    wdm_het_fill_global_jax as gb_wdm_het_fill_global_jax,
    wdm_het_get_ll_grad_jax as gb_wdm_het_get_ll_grad_jax,
    wdm_het_get_ll_jax as gb_wdm_het_get_ll_jax,
    wdm_het_hessian_jax as gb_wdm_het_hessian_jax,
    wdm_het_swap_ll_grad_jax as gb_wdm_het_swap_ll_grad_jax,
    wdm_het_swap_ll_jax as gb_wdm_het_swap_ll_jax,
)

__all__ = [
    "gb_wdm_het_fill_global_jax",
    "gb_wdm_het_get_ll_jax",
    "gb_wdm_het_swap_ll_jax",
    "gb_wdm_het_get_ll_grad_jax",
    "gb_wdm_het_swap_ll_grad_jax",
    "gb_wdm_het_hessian_jax",
]

"""``GBComputationGroupWrap`` of the backend ``gbgpu_jax``: the C++ class of this name, in JAX.

:class:`GBComputationGroupWrapJAX` has the methods of the C++ class. Those for the chunked heterodyne
in the wavelet domain work, and there are two more, for the first and second derivatives. They come
from :class:`lisatools.jax.wdm.computation_group.WDMHetComputationGroupJAX`, which is the same for
every source; here they only get the source, and their names. Every other method raises
``NotImplementedError`` when it is called.

Use it through :class:`gbgpu.gbcomps.GBWDMComputations` with ``force_backend="jax"``.

The methods ``gb_wdm_get_ll``, ``gb_wdm_fill_global`` and ``gb_wdm_swap_ll`` are of the direct
wavelet-domain path, which the C++ class has no more. They call the functions of
:mod:`gbgpu.jax.wdm.kernels`.

JAX arrays cannot be written to. The methods write their results into the numpy arrays that they are
given.
"""
from __future__ import annotations

import numpy as np

from lisatools.jax.response.base import JaxAmpPhaseSource
from lisatools.jax.response.tdi_on_the_fly import copy_into as _copy_into
from lisatools.jax.wdm.computation_group import WDMHetComputationGroupJAX

from ..sources.ucb import JaxUCBSource
from .kernels import (
    DEFAULT_NUM_DIFF,
    gb_wdm_fill_global_jax,
    gb_wdm_get_ll_jax,
    gb_wdm_swap_ll_jax,
)


def _not_in_jax(name):
    """A method that says that JAX does not have it, when it is called."""
    def method(self, *args, **kwargs):
        raise NotImplementedError(
            f"{name} is not available in the JAX backend of GBGPU. "
            "Use force_backend='cpu' or one of the CUDA backends here.")
    method.__name__ = name
    method.__doc__ = "Not written in JAX: raises ``NotImplementedError``."
    return method


#: The methods of the C++ class that have no JAX version.
NOT_IN_JAX = (
    "gb_wdm_het_get_fstat_ll",
    "gb_fd_fill_global",
    "gb_fd_get_ll",
    "gb_fd_get_ll_grad",
    "gb_fd_swap_ll",
    "gb_lookup_carrier_ref",
    "gb_lookup_fill",
    "gb_lookup_get_ll",
    "gb_signal_het_fill_global_in_kernel",
    "gb_signal_het_fstat_get_ll",
    "gb_signal_het_get_ll",
    "gb_signal_het_get_ll_grad_in_kernel",
    "gb_signal_het_get_ll_in_kernel",
    "gb_signal_het_get_ll_sparse",
    "gb_signal_het_make_reference",
    "gb_signal_het_make_reference_carrier",
    "gb_signal_het_v3_get_ll",
    "gb_signal_het_v4_get_ll",
    "gb_signal_het_v5_get_ll",
)


class GBComputationGroupWrapJAX(WDMHetComputationGroupJAX):
    """JAX analog of the C++ ``GBComputationGroupWrap``.

    Args:
        source_cls (type, optional): Subclass of
            :class:`~lisatools.jax.response.base.JaxAmpPhaseSource` to use in place of
            :class:`~gbgpu.jax.sources.ucb.JaxUCBSource`.
        num_diff (int, optional): Only for the direct path: layers on each side of the anchor
            ``int(f / layer_df)`` into which a pixel goes. Default 2, as in C++.
    """

    _source_cls = JaxUCBSource

    gb_wdm_het_get_ll = WDMHetComputationGroupJAX.wdm_het_get_ll
    gb_wdm_het_swap_ll = WDMHetComputationGroupJAX.wdm_het_swap_ll
    gb_wdm_het_fill_global = WDMHetComputationGroupJAX.wdm_het_fill_global
    gb_wdm_het_get_ll_grad = WDMHetComputationGroupJAX.wdm_het_get_ll_grad
    gb_wdm_het_swap_ll_grad = WDMHetComputationGroupJAX.wdm_het_swap_ll_grad
    gb_wdm_het_hessian = WDMHetComputationGroupJAX.wdm_het_hessian

    def __init__(self, source_cls=None, num_diff: int = DEFAULT_NUM_DIFF):
        super().__init__(source_cls)
        self.num_diff = int(num_diff)

    def _resolve_source(self, t_ref: float) -> JaxAmpPhaseSource:
        return self._source_cls(t_ref=float(t_ref))

    # ----------------------------------------------------------------
    # gb_wdm_get_ll
    # ----------------------------------------------------------------
    def gb_wdm_get_ll(
        self, d_h_out, h_h_out,
        cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
        params_in, data_index, noise_index,
        num_bin, nparams, T, t_ref, tdi_type, deriv_delta_t,
    ):
        source = self._resolve_source(t_ref)
        # Re-shape the flat params buffer to (num_bin, nparams).
        p2d = np.asarray(params_in).reshape(num_bin, nparams)
        d_h_arr, h_h_arr = gb_wdm_get_ll_jax(
            p2d, np.asarray(data_index), np.asarray(noise_index),
            source, cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
            float(T), float(t_ref), int(tdi_type),
            deriv_delta_t=float(deriv_delta_t),
            num_diff=self.num_diff,
        )
        _copy_into(d_h_out, d_h_arr)
        _copy_into(h_h_out, h_h_arr)

    # ----------------------------------------------------------------
    # gb_wdm_fill_global
    # ----------------------------------------------------------------
    def gb_wdm_fill_global(
        self, templates,
        cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
        params_in, data_index, factors,
        num_bin, nparams, T, t_ref, tdi_type, deriv_delta_t,
    ):
        source = self._resolve_source(t_ref)
        p2d = np.asarray(params_in).reshape(num_bin, nparams)
        # Start from the existing templates value (read once into JAX
        # space), accumulate, copy back to the caller's buffer.
        tmpl_in = np.asarray(templates).copy()  # snapshot current state
        import jax.numpy as jnp
        tmpl_jax = jnp.asarray(tmpl_in)
        out = gb_wdm_fill_global_jax(
            tmpl_jax, p2d, np.asarray(data_index), np.asarray(factors),
            source, cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
            float(T), float(t_ref), int(tdi_type),
            deriv_delta_t=float(deriv_delta_t),
            num_diff=self.num_diff,
        )
        _copy_into(templates, out)

    # ----------------------------------------------------------------
    # gb_wdm_swap_ll
    # ----------------------------------------------------------------
    def gb_wdm_swap_ll(
        self,
        d_h_add_out, d_h_remove_out, add_add_out, remove_remove_out, add_remove_out,
        cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
        params_add_in, params_remove_in, data_index, noise_index,
        num_bin, nparams, T, t_ref, tdi_type, deriv_delta_t,
    ):
        source = self._resolve_source(t_ref)
        pa = np.asarray(params_add_in).reshape(num_bin, nparams)
        pr = np.asarray(params_remove_in).reshape(num_bin, nparams)
        d_h_a, d_h_r, aa, rr, ar = gb_wdm_swap_ll_jax(
            pa, pr, np.asarray(data_index), np.asarray(noise_index),
            source, cpp_orbits, cpp_tdi_config, cpp_wdm_lookup, cpp_wdm,
            float(T), float(t_ref), int(tdi_type),
            deriv_delta_t=float(deriv_delta_t),
            num_diff=self.num_diff,
        )
        _copy_into(d_h_add_out, d_h_a)
        _copy_into(d_h_remove_out, d_h_r)
        _copy_into(add_add_out, aa)
        _copy_into(remove_remove_out, rr)
        _copy_into(add_remove_out, ar)


for _name in NOT_IN_JAX:
    setattr(GBComputationGroupWrapJAX, _name, _not_in_jax(_name))

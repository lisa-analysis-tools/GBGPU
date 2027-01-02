"""The signal of galactic binaries on the fly, in JAX.

:func:`gb_run_wave_tdi` is :func:`lisatools.jax.response.tdi_on_the_fly.run_wave_tdi`, which takes
any source, with the source of this package. It is a pure function of the parameters and times, so
``jax.grad`` / ``jax.jit`` / ``jax.vmap`` work (used in the LATW tutorial
``08_BackendsAndDevWorkflow``). ``orbits`` / ``tdi_config`` are
:class:`lisatools.jax.orbits.OrbitsWrapJAX` /
:class:`lisatools.jax.response.tdi_config.TDIConfigWrapJAX`; the sky angles are read in
the orbits' frame. :class:`gbgpu.jax.wrappers.GBTDIonTheFlyWrapJAX` has the interface of the C++ class.
"""
from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp

from lisatools.jax.orbits import OrbitsWrapJAX
from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
from lisatools.jax.response.tdi_on_the_fly import run_wave_tdi


def gb_run_wave_tdi(params: jnp.ndarray, t_arr: jnp.ndarray,
                    t_ref: float,
                    orbits: OrbitsWrapJAX,
                    tdi_config: TDIConfigWrapJAX
                    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JAX analog of ``gb_run_wave_tdi_wrap``: :func:`run_wave_tdi` with the UCB source.

    Builds a :class:`~gbgpu.jax.sources.ucb.JaxUCBSource` at ``t_ref`` on every call.

    Args:
        params: ``(num_bin, 9)`` or ``(9 * num_bin,)`` UCB parameters per binary; layout
            from :class:`~gbgpu.jax.sources.ucb.JaxUCBSource`.
        t_arr: Times [s], ``(num_bin, N)`` or ``(N,)``.
        t_ref: UCB reference time [s].
        orbits: JAX orbits (:class:`lisatools.jax.orbits.OrbitsWrapJAX`).
        tdi_config: JAX TDI configuration
            (:class:`lisatools.jax.response.tdi_config.TDIConfigWrapJAX`).

    Returns:
        tuple: ``(M, tdi_amp, tdi_phase, phase_ref)`` -- same shape contract as
        :func:`run_wave_tdi`.

    Example:
        .. code-block:: python

            import jax
            from gbgpu.jax.tdi_on_the_fly import gb_run_wave_tdi

            jax.config.update("jax_enable_x64", True)
            # orbits_jax / tdi_jax: the JAX orbit and TDI wraps on the jax backend
            M, amp, phase, phase_ref = gb_run_wave_tdi(theta[None, :], t_arr[None, :],
                                                       t_ref, orbits_jax, tdi_jax)
            h_td = M[0].real                     # (nchannels, N)
    """
    from .sources.ucb import JaxUCBSource
    source = JaxUCBSource(t_ref=t_ref)
    return run_wave_tdi(params, t_arr, source, orbits, tdi_config)


def sobbh_run_wave_tdi(params: jnp.ndarray, t_arr: jnp.ndarray,
                       t_ref: float,
                       orbits: OrbitsWrapJAX,
                       tdi_config: TDIConfigWrapJAX
                       ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JAX analog of ``sobbh_run_wave_tdi_wrap``.

    See :func:`gb_run_wave_tdi`; the only difference is the source, which comes from BBHx, with 11
    parameters instead of 9.
    """
    from bbhx.jax.sources.sobbh import JaxSOBBHSource
    source = JaxSOBBHSource(t_ref=t_ref)
    return run_wave_tdi(params, t_arr, source, orbits, tdi_config)

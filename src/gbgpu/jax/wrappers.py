"""The classes of the C++ module that make a signal on the fly, in JAX.

:class:`GBTDIonTheFlyWrapJAX` is ``GBTDIonTheFlyWrap`` of the backend ``gbgpu_jax``. The work is done
by :class:`lisatools.jax.response.tdi_on_the_fly.TDIonTheFlyWrapJAX`, which is the same for every
source. ``run_wave_tdi`` returns JAX arrays, and ``run_wave_tdi_wrap`` fills numpy arrays as the C++
method does.
"""
from __future__ import annotations

from lisatools.jax.response.tdi_on_the_fly import TDIonTheFlyWrapJAX

from .sources.ucb import JaxUCBSource


class GBTDIonTheFlyWrapJAX(TDIonTheFlyWrapJAX):
    """JAX analog of ``GBTDIonTheFlyWrapCPU/GPU``."""

    _source_cls = JaxUCBSource


class SOBBHTDIonTheFlyWrapJAX(TDIonTheFlyWrapJAX):
    """JAX analog of ``SOBBHTDIonTheFlyWrapCPU/GPU``. Needs BBHx, which has the source."""

    @property
    def _source_cls(self):
        from bbhx.jax.sources.sobbh import JaxSOBBHSource

        return JaxSOBBHSource

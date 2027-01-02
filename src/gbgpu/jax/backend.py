"""The backend ``gbgpu_jax``: galactic binaries in JAX.

Its method table has the slots of the C++ backends (:class:`gbgpu.cutils.GBGPUBackendMethods`), filled
in three ways: with the JAX classes of lisatools (orbits, TDI configuration, wavelet settings), with
the two classes of GBGPU (:class:`~gbgpu.jax.wrappers.GBTDIonTheFlyWrapJAX` and
:class:`~gbgpu.jax.wdm.computation_group.GBComputationGroupWrapJAX`), and where there is no JAX version
with a stand-in that raises ``NotImplementedError`` when it is used.
"""
from __future__ import annotations

from lisatools.jax.backend import JaxBackend, fill_table, jax_methods

from ..cutils import GBGPUBackend, GBGPUBackendMethods


class GBGPUJaxBackend(JaxBackend, GBGPUBackend):
    """JAX backend, registered as ``gbgpu_jax``; there is no compiled module.

    Get it with ``gbgpu.get_backend("jax")`` or pick it per object with ``force_backend="jax"``.
    JAX is imported when the backend is first asked for, and not with ``import gbgpu``.

    Raises:
        gpubackendtools.gpubackendtools.MissingDependencies: JAX is not installed.

    Example:
        .. code-block:: python

            import gbgpu

            gbgpu.get_backend("jax").name   # "gbgpu_jax"
    """

    _backend_name: str = "gbgpu_backend_jax"
    _name = "gbgpu_jax"

    def __init__(self, *args, **kwargs):
        methods = jax_methods()
        from .wdm.computation_group import GBComputationGroupWrapJAX
        from .wrappers import GBTDIonTheFlyWrapJAX

        methods = fill_table(
            GBGPUBackendMethods, "gbgpu", **methods,
            GBTDIonTheFlyWrap=GBTDIonTheFlyWrapJAX,
            GBComputationGroupWrap=GBComputationGroupWrapJAX,
        )
        JaxBackend.__init__(self, methods)
        GBGPUBackend.__init__(self, methods)

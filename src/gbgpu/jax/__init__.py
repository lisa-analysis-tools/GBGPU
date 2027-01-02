"""Galactic binaries in JAX: the backend ``gbgpu_jax`` and its source.

* :mod:`gbgpu.jax.backend`: the backend. ``force_backend="jax"`` takes it.
* :mod:`gbgpu.jax.sources`: the source, :class:`~gbgpu.jax.sources.ucb.JaxUCBSource`.
* :mod:`gbgpu.jax.wrappers` and :mod:`gbgpu.jax.wdm.computation_group`: the classes with the interface of the
  C++ ones.
* :mod:`gbgpu.jax.tdi_on_the_fly` and :mod:`gbgpu.jax.wdm`: functions for JAX users.

What is the same for every source is in :mod:`lisatools.jax`, as the C++ templates are in lisatools: the orbits, the
response, and the chunked heterodyne with its derivatives. Importing this package imports JAX, and ``import gbgpu``
does not import this package. Without JAX it imports with an empty ``__all__``.
"""
from __future__ import annotations

try:
    import jax  # noqa: F401
    import jax.numpy as jnp  # noqa: F401
    _HAS_JAX = True
except (ImportError, ModuleNotFoundError):
    _HAS_JAX = False

if _HAS_JAX:
    from . import sources, wdm

    __all__ = ["sources", "wdm"]
else:
    __all__ = []

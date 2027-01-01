"""Definition of GBGPU package common exceptions.

:class:`GBGPUException` is the root of the classes defined here. ``ExceptionGroup`` is
re-exported (the builtin on Python >= 3.11, the ``exceptiongroup`` backport otherwise).
The module is star-imported into :mod:`gbgpu.cutils` AFTER
``gpubackendtools.exceptions``, so ``gbgpu.cutils.CudaException``,
``gbgpu.cutils.CuPyException`` and ``gbgpu.cutils.MissingDependency`` are the GBGPU
classes below, not the same-named classes of :mod:`gpubackendtools.exceptions` (an
``except`` on one does not catch the other).

Note:
    No GBGPU code raises any of these classes.
"""

try:
    from exceptiongroup import ExceptionGroup
except (ImportError, ModuleNotFoundError):
    ExceptionGroup = ExceptionGroup


class GBGPUException(Exception):
    """Base class for GBGPU package exceptions."""

    pass


class CudaException(GBGPUException):
    """Base class for CUDA-related exceptions."""

    pass


class CuPyException(GBGPUException):
    """Base class for CuPy-related exceptions."""

    pass


class MissingDependency(GBGPUException):
    """Exception raised when a required dependency is missing."""

    pass

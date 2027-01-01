"""GBGPU backend definitions.

Phase 3L.7k (2026-06-04): GBGPU backends now compose the LAT
``LISAToolsBackend`` surface (Orbits / WDM / FD / Spline / response
Wraps) with GBGPU's own GB-specific Wraps
(`GBTDIonTheFlyWrap`, `GBComputationGroupWrap`, `GBGPUComputationWrap`).
Each module loader imports both ``lisatools_backend_<flavor>.pycppdetector``
and ``gbgpu_backend_<flavor>.cgbgpu`` so a single
``gbgpu.get_backend(name)`` call returns a backend object carrying
every native symbol the GB pipeline needs.

This is the GBGPU-side counterpart to the post-Phase-3L.7k LAT backend
extension; the previously-separate ``fastlisaresponse_<flavor>``
backend family (defined in lisa-on-gpu) is being retired in favor of
this composition.

Contents: :class:`GBGPUBackendMethods` (the symbol container),
:class:`GBGPUBackend` (the mixin copying it onto a backend), the concrete
:class:`GBGPUCpuBackend`, :class:`GBGPUCuda11xBackend`, :class:`GBGPUCuda12xBackend`,
:class:`GBGPUCuda13xBackend` (registered as ``gbgpu_cpu`` / ``gbgpu_cuda11x`` /
``gbgpu_cuda12x`` / ``gbgpu_cuda13x`` by ``gbgpu/__init__.py``), and the loader helpers.
Each loader also imports ``gbt_backend_<flavor>.interp`` for ``CubicSplineWrap`` (GBT is
its single registrant) and instantiates one ``GBGPUComputationWrap``, whose ``get_ll`` and
``fill_global`` (gbgpu_utils) work on templates that exist already. The global fit
loads ``gbgpu_cuda13x`` on the compute ranks and ``gbgpu_cpu`` for the warm-start referee
and the monitor.
"""

from __future__ import annotations
import logging

import dataclasses
import typing

from gpubackendtools.exceptions import *
from gpubackendtools.gpubackendtools import (
    BackendUnavailableException,  # the class that the registry catches
    CpuBackend,
    Cuda11xBackend,
    Cuda12xBackend,
    Cuda13xBackend,
    MissingDependencies,
)
from lisatools.cutils import (
    LISAToolsBackend,
    LISAToolsBackendMethods,
)

from ..utils.exceptions import *


@dataclasses.dataclass
class GBGPUBackendMethods(LISAToolsBackendMethods):
    """Container of native symbols exposed by a GBGPU backend.

    Extends :class:`lisatools.cutils.LISAToolsBackendMethods` with the
    GB-specific Wraps that the chunked-het + FD pipelines need. Built by the loaders
    below from :func:`_lat_methods_from_pycppdetector` + :func:`_gb_methods_from_cgbgpu`;
    the LAT keyword-only optional fields (``sobbh_lookup``, ``gb_inmodel_gate_compact``,
    ``gb_inmodel_accept_apply``, ``TDDenseTDIWaveformWrap``, ``wdm_lookup_sum``) are not
    filled and stay ``None`` on GBGPU backends.

    Attributes:
        GBTDIonTheFlyWrap (type): ``GBTDIonTheFlyWrap{CPU,GPU}`` -- the GB
            source-class wrap (carved to GBGPU at Phase 3L.7g).
        GBComputationGroupWrap (type): ``GBComputationGroupWrap{CPU,GPU}`` --
            the GB chunked-het + FD + signal-het + lookup computation group
            (carved to GBGPU at Phase 3L.7g).
        get_ll (Callable): ``GBGPUComputationWrap.get_ll`` (gbgpu_utils) of the single
            wrap instance.
        fill_global (Callable): ``GBGPUComputationWrap.fill_global`` (gbgpu_utils).
    """

    GBTDIonTheFlyWrap: object
    GBComputationGroupWrap: object
    get_ll: typing.Callable[(...), None]
    fill_global: typing.Callable[(...), None]


class GBGPUBackend(LISAToolsBackend):
    """Mixin attaching GBGPU-specific symbols on top of a LAT backend.

    Inherits :class:`lisatools.cutils.LISAToolsBackend` so concrete
    GBGPU backends expose every LAT native symbol (OrbitsWrap,
    TDIConfigWrap, WDM/FD/Spline wraps, TDITypeDict) plus the
    GB-specific Wraps. Consumer code can do ``self.backend.OrbitsWrap``
    and ``self.backend.GBTDIonTheFlyWrap`` on the same object.

    Args:
        gbgpu_backend_methods (GBGPUBackendMethods): The loaded symbols; the LAT fields
            are copied by ``LISAToolsBackend.__init__``, then the four GB ones.

    Raises:
        AssertionError: If ``gbgpu_backend_methods`` is not a :class:`GBGPUBackendMethods`.
    """

    GBTDIonTheFlyWrap: object
    GBComputationGroupWrap: object
    get_ll: typing.Callable[(...), None]
    fill_global: typing.Callable[(...), None]

    def __init__(self, gbgpu_backend_methods):
        # Populate LAT-side fields first so the order matches LAT's
        # backend layout exactly.
        assert isinstance(gbgpu_backend_methods, GBGPUBackendMethods)
        LISAToolsBackend.__init__(self, gbgpu_backend_methods)

        # GB-specific.
        self.GBTDIonTheFlyWrap = gbgpu_backend_methods.GBTDIonTheFlyWrap
        self.GBComputationGroupWrap = gbgpu_backend_methods.GBComputationGroupWrap
        self.get_ll = gbgpu_backend_methods.get_ll
        self.fill_global = gbgpu_backend_methods.fill_global


# --- module-loader helper ------------------------------------------------

def _lat_methods_from_pycppdetector(_lat_pd, _gbt_interp, *, gpu: bool, xp):
    """Build a LAT methods dict from a ``lisatools_backend_*.pycppdetector`` module.

    Pulled out so each GBGPU loader (cpu/cuda11x/cuda12x/cuda13x) can
    share the populate code without copy-pasting the fields.

    Args:
        _lat_pd (module): ``lisatools_backend_<flavor>.pycppdetector``.
        _gbt_interp (module): ``gbt_backend_<flavor>.interp`` (``CubicSplineWrap``).
        gpu (bool): Take the ``*GPU`` class variants (else ``*CPU``).
        xp (module): ``numpy`` or ``cupy``.

    Returns:
        dict: The required :class:`lisatools.cutils.LISAToolsBackendMethods` fields
        (``OrbitsWrap`` ... ``TDITypeDict``, ``xp``) as keyword arguments.

    Raises:
        AttributeError: If the native module lacks one of the symbols (a stale build).
    """
    suffix = "GPU" if gpu else "CPU"
    return {
        "OrbitsWrap": getattr(_lat_pd, f"OrbitsWrap{suffix}"),
        "Orbits": getattr(_lat_pd, f"Orbits{suffix}"),
        "check_orbits": _lat_pd.check_orbits,
        "TDSplineTDIWaveformWrap": getattr(_lat_pd, f"TDSplineTDIWaveformWrap{suffix}"),
        "FDSplineTDIWaveformWrap": getattr(_lat_pd, f"FDSplineTDIWaveformWrap{suffix}"),
        "LISAResponseWrap": getattr(_lat_pd, f"LISAResponseWrap{suffix}"),
        "LISAResponse": getattr(_lat_pd, f"LISAResponse{suffix}"),
        "TDIConfigWrap": getattr(_lat_pd, f"TDIConfigWrap{suffix}"),
        "TDIConfig": getattr(_lat_pd, f"TDIConfig{suffix}"),
        # stft_tof merge (2026-06): XYZ sensitivity backend + galactic grid
        # reactivated on the LAT backend table; mirror them here.
        "SensitivityMatrixWrap": getattr(_lat_pd, f"XYZSensitivityMatrixWrap{suffix}"),
        "GalacticGridSetup": _lat_pd.GalacticGridSetup,
        "GalacticGridWrap": getattr(_lat_pd, f"GalacticGridWrap{suffix}"),
        "psd_likelihood": _lat_pd.psd_likelihood,
        "compute_logpdf": _lat_pd.compute_logpdf,
        # GBT is the single registrant for CubicSplineWrap (same pattern
        # as this package consuming LAT's OrbitsWrap).
        "CubicSplineWrap": getattr(_gbt_interp, f"CubicSplineWrap{suffix}"),
        "WDMSettingsWrap": getattr(_lat_pd, f"WDMSettingsWrap{suffix}"),
        "WDMDomainWrap": getattr(_lat_pd, f"WDMDomainWrap{suffix}"),
        "FDDomainWrap": getattr(_lat_pd, f"FDDomainWrap{suffix}"),
        # stft_tof merge (2026-06): LAT's LISAToolsBackendMethods now carries
        # the STFT/FD domain wraps (STFTDomainWrap, FDDomainForStftWrap,
        # STFTFresnelWrap) as required fields; mirror them here so the GBGPU
        # backend composition supplies them.
        "STFTDomainWrap": getattr(_lat_pd, f"STFTDomainWrap{suffix}"),
        "FDDomainForStftWrap": getattr(_lat_pd, f"FDDomainForStftWrap{suffix}"),
        "STFTFresnelWrap": getattr(_lat_pd, f"STFTFresnelWrap{suffix}"),
        "TDITypeDict": {"XYZ": _lat_pd.TDI_XYZ, "AET": _lat_pd.TDI_AET, "AE": _lat_pd.TDI_AE},
        "xp": xp,
    }


def _gb_methods_from_cgbgpu(_cgbgpu, *, gpu: bool):
    """Build the GB-specific portion of GBGPUBackendMethods.

    Instantiates ONE ``GBGPUComputationWrap{CPU,GPU}`` per call (i.e. per backend load).

    Args:
        _cgbgpu (module): ``gbgpu_backend_<flavor>.cgbgpu``.
        gpu (bool): Take the ``*GPU`` class variants (else ``*CPU``).

    Returns:
        dict: ``GBTDIonTheFlyWrap``, ``GBComputationGroupWrap``, ``get_ll`` and
        ``fill_global``.
    """
    suffix = "GPU" if gpu else "CPU"
    _gbcomp = getattr(_cgbgpu, f"GBGPUComputationWrap{suffix}")()
    return {
        "GBTDIonTheFlyWrap": getattr(_cgbgpu, f"GBTDIonTheFlyWrap{suffix}"),
        "GBComputationGroupWrap": getattr(_cgbgpu, f"GBComputationGroupWrap{suffix}"),
        "get_ll": _gbcomp.get_ll,
        "fill_global": _gbcomp.fill_global,
    }


# --- concrete backends ---------------------------------------------------


def _check_header_version(own, lat):
    """Refuse a lisatools whose C++ headers are not those that this package was compiled with.

    The two exchange C++ objects, so another layout would give wrong numbers or a crash. A module
    without the number was built before there was one, and is not checked.

    Args:
        own (module): ``gbgpu_backend_<flavor>.cgbgpu``.
        lat (module): ``lisatools_backend_<flavor>.pycppdetector``.

    Raises:
        BackendUnavailableException: If both have a number and they differ.
    """
    numbers = [getattr(m, "LISATOOLS_HEADER_ABI_VERSION", None) for m in (own, lat)]
    if None not in numbers and numbers[0] != numbers[1]:
        message = (
            "gbgpu was compiled with version {} of the C++ headers of lisatools, and the installed "
            "lisatools has version {}. Install versions of gbgpu and lisaanalysistools that were "
            "released together, or build gbgpu again.".format(*numbers)
        )
        # not only raised: without a backend by name, the next one is taken without a word
        logging.getLogger(__name__).warning(message)
        raise BackendUnavailableException(message)


class GBGPUCpuBackend(CpuBackend, GBGPUBackend):
    """CPU backend backed by ``lisatools_backend_cpu.pycppdetector`` +
    ``gbgpu_backend_cpu.cgbgpu``.

    Registered as ``gbgpu_cpu``; reach it with ``gbgpu.get_backend("cpu")`` or
    ``force_backend="cpu"`` on any GBGPU class. ``xp`` is ``numpy``. The registry
    constructs it.

    Args:
        *args: Forwarded to :class:`gpubackendtools.gpubackendtools.CpuBackend`.
        **kwargs: Forwarded to :class:`gpubackendtools.gpubackendtools.CpuBackend`.

    Raises:
        BackendUnavailableException: If a native module (``gbt_backend_cpu``,
            ``gbgpu_backend_cpu`` or ``lisatools_backend_cpu``) cannot be imported.

    Example:
        .. code-block:: python

            import gbgpu

            backend = gbgpu.get_backend("cpu")
            backend.name  # "gbgpu_cpu"
    """

    _backend_name = "gbgpu_backend_cpu"
    _name = "gbgpu_cpu"

    def __init__(self, *args, **kwargs):
        CpuBackend.__init__(self, *args, **kwargs)
        GBGPUBackend.__init__(self, self.cpu_methods_loader())

    @staticmethod
    def cpu_methods_loader() -> GBGPUBackendMethods:
        """Import the three CPU native modules and build the symbol container.

        Returns:
            GBGPUBackendMethods: CPU class variants, ``xp = numpy``.

        Raises:
            BackendUnavailableException: If a native module cannot be imported.
        """
        try:
            import gbt_backend_cpu.interp
            import gbgpu_backend_cpu.cgbgpu
            import lisatools_backend_cpu.pycppdetector
        except (ModuleNotFoundError, ImportError) as e:
            raise BackendUnavailableException("'cpu' backend could not be imported.") from e
        _check_header_version(gbgpu_backend_cpu.cgbgpu, lisatools_backend_cpu.pycppdetector)

        numpy = GBGPUCpuBackend.check_numpy()
        return GBGPUBackendMethods(
            **_lat_methods_from_pycppdetector(
                lisatools_backend_cpu.pycppdetector, gbt_backend_cpu.interp, gpu=False, xp=numpy
            ),
            **_gb_methods_from_cgbgpu(gbgpu_backend_cpu.cgbgpu, gpu=False),
        )


def _make_cuda_loader(flavor):
    """Generate the cuda*x_module_loader function body.

    Args:
        flavor (str): ``"cuda11x"``, ``"cuda12x"`` or ``"cuda13x"``.

    Returns:
        Callable[[], GBGPUBackendMethods]: Loader importing ``gbgpu_backend_<flavor>.cgbgpu``,
        ``gbt_backend_<flavor>.interp`` and ``lisatools_backend_<flavor>.pycppdetector``,
        then ``cupy``, and building the GPU-variant container with ``xp = cupy``. It raises
        ``BackendUnavailableException`` if a native module is missing, and
        ``MissingDependencies`` if ``cupy`` is.
    """

    def _loader() -> GBGPUBackendMethods:
        gb_mod_name = f"gbgpu_backend_{flavor}"
        lat_mod_name = f"lisatools_backend_{flavor}"
        try:
            import importlib

            gb_mod = importlib.import_module(f"{gb_mod_name}.cgbgpu")
            gbt_mod = importlib.import_module(f"gbt_backend_{flavor}.interp")
            lat_mod = importlib.import_module(f"{lat_mod_name}.pycppdetector")
        except (ModuleNotFoundError, ImportError) as e:
            raise BackendUnavailableException(
                f"'{flavor}' backend could not be imported."
            ) from e
        _check_header_version(gb_mod, lat_mod)

        try:
            import cupy
        except (ModuleNotFoundError, ImportError) as e:
            raise MissingDependencies(
                f"'{flavor}' backend requires cupy",
                pip_deps=[f"cupy-{flavor}"],
            ) from e

        return GBGPUBackendMethods(
            **_lat_methods_from_pycppdetector(lat_mod, gbt_mod, gpu=True, xp=cupy),
            **_gb_methods_from_cgbgpu(gb_mod, gpu=True),
        )

    return _loader


class GBGPUCuda11xBackend(Cuda11xBackend, GBGPUBackend):
    """CUDA 11.x backend (``gbgpu_cuda11x``, ``xp = cupy``).

    Native modules ``gbgpu_backend_cuda11x.cgbgpu``, ``lisatools_backend_cuda11x``,
    ``gbt_backend_cuda11x``. Registered; not used by the production runs. Construction
    runs the gpubackendtools CUDA checks (``Cuda11xBackend.__init__``), then the loader
    from :func:`_make_cuda_loader`.

    Args:
        *args: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda11xBackend`.
        **kwargs: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda11xBackend`.
    """

    _backend_name: str = "gbgpu_backend_cuda11x"
    _name = "gbgpu_cuda11x"
    cuda11x_module_loader = staticmethod(_make_cuda_loader("cuda11x"))

    def __init__(self, *args, **kwargs):
        Cuda11xBackend.__init__(self, *args, **kwargs)
        GBGPUBackend.__init__(self, self.cuda11x_module_loader())


class GBGPUCuda12xBackend(Cuda12xBackend, GBGPUBackend):
    """CUDA 12.x backend (``gbgpu_cuda12x``, ``xp = cupy``).

    Native modules ``gbgpu_backend_cuda12x.cgbgpu``, ``lisatools_backend_cuda12x``,
    ``gbt_backend_cuda12x``. Registered; not used by the production runs.

    Args:
        *args: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda12xBackend`.
        **kwargs: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda12xBackend`.
    """

    _backend_name: str = "gbgpu_backend_cuda12x"
    _name = "gbgpu_cuda12x"
    cuda12x_module_loader = staticmethod(_make_cuda_loader("cuda12x"))

    def __init__(self, *args, **kwargs):
        Cuda12xBackend.__init__(self, *args, **kwargs)
        GBGPUBackend.__init__(self, self.cuda12x_module_loader())


class GBGPUCuda13xBackend(Cuda13xBackend, GBGPUBackend):
    """CUDA 13.x backend (``gbgpu_cuda13x``, ``xp = cupy``): the global-fit GPU backend.

    Native modules ``gbgpu_backend_cuda13x.cgbgpu`` (built for sm_80 / sm_90 by default),
    ``lisatools_backend_cuda13x``, ``gbt_backend_cuda13x``. The production launchers set
    ``GPU_BACKEND=cuda13x``.

    Args:
        *args: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda13xBackend`.
        **kwargs: Forwarded to :class:`gpubackendtools.gpubackendtools.Cuda13xBackend`.

    Example:
        .. code-block:: python

            import gbgpu

            backend = gbgpu.get_backend("cuda13x")  # or gbgpu.get_backend("cuda")
            backend.set_cuda_device(0)
    """

    _backend_name: str = "gbgpu_backend_cuda13x"
    _name = "gbgpu_cuda13x"
    cuda13x_module_loader = staticmethod(_make_cuda_loader("cuda13x"))

    def __init__(self, *args, **kwargs):
        Cuda13xBackend.__init__(self, *args, **kwargs)
        GBGPUBackend.__init__(self, self.cuda13x_module_loader())

# Phase 3L.7i (2026-06-04): GB chunked-heterodyne Python frontend moved
# from lisa-on-gpu's fastlisaresponse package to GBGPU as part of the
# lisa-on-gpu full-retirement work. lisa-on-gpu keeps a thin deprecation
# shim at fastlisaresponse.gbcomps that re-exports from here.
#
# Phase 3L.7p-followup (2026-06-06): the shared chunked-heterodyne
# Python frontend (the ~885-line ``GBWDMComputations`` class body) and
# its helper functions moved further to ``lisatools.chunked_het`` and
# ``lisatools.wdm_het`` so the SOBBH side (which now lives in
# ``bbhx.sobbhcomps``) can share them without introducing a BBHx ->
# GBGPU import dependency. ``GBWDMComputations`` here is now a thin
# GB-physics sub-class that only sets the routing constants.
#
# Architectural rule (sprint-wide, user direction 2026-06-06):
#   * GB-specific code     -> GBGPU
#   * SOBBH-specific code  -> BBHx
#   * Shared GB <-> SOBBH  -> LISAanalysistools (lisatools)
import bisect
import math
import warnings
from contextlib import nullcontext
from copy import deepcopy
from typing import Optional

import numpy as np

from lisatools.chunked_het import WDMComputationsBase
from lisatools.detector import EqualArmlengthOrbits, Orbits
from lisatools.domains import WDMSettings
from lisatools.response.directresponse import (
    ecliptic_to_icrs,
    warn_deprecated_frame_conversion,
)
from lisatools.response.tdiconfig import TDIConfig
from lisatools.utils.utility import get_array_module

# Phase 3L.7k (2026-06-04): GBFDComputations (the FD chunked-heterodyne
# analog of WDMComputationsBase) still dispatches through gbgpu's own
# ParallelModule (prefix gbgpu_) because it needs the GB-specific Wraps
# (GBTDIonTheFlyWrap, GBComputationGroupWrap) that only the
# gbgpu_<flavor> composed backend carries. ``GBWDMComputations`` inherits
# from the lisatools shared base which already supports per-class
# ``_BACKEND_PREFIX`` overrides, so it no longer needs the gbgpu-local
# alias -- it just sets ``_BACKEND_PREFIX = "gbgpu"`` directly.
from .parallelbase import GBGPUParallelModule as FastLISAResponseParallelModule

from .wdm_het import USE_RECOMMENDED_TUKEY


class GBWDMComputations(WDMComputationsBase):
    """Source-side WDM-domain GB likelihood (chunked-heterodyne path).

    Routes through the chunked-heterodyne kernel set
    ``gb_wdm_het_{fill_global, get_ll, swap_ll}`` on the backend (C++
    on CPU / CUDA, JAX on the ``jax`` backend).

    See :class:`lisatools.chunked_het.WDMComputationsBase` for the
    full method surface (``fill_global_wdm`` / ``get_ll_wdm`` /
    ``get_swap_ll_wdm`` / ``get_ll_grad_wdm`` / ``get_fstat_ll_wdm`` /
    ``get_swap_ll_grad_wdm``). This sub-class only specifies the
    GB-specific routing constants below; everything else is inherited.

    Param order (matches ``GBTDIonTheFly``):
        ``(amp, f0, fdot, fddot, phi0, inc, psi, lam, beta)``.
    """

    # GB chunked-het uses gbgpu_<flavor> backends (carry
    # GBComputationGroupWrap + the gb_wdm_het_* kernel family).
    _BACKEND_PREFIX = "gbgpu"
    _WRAP_ATTR = "GBComputationGroupWrap"
    _METHOD_PREFIX = "gb_wdm_het"
    _NPARAMS = 9
    _F0_PARAM_INDEX = 1   # GBTDIonTheFly: params[1] = f0


class _FDHolderBinding:
    """One holder's live FD-domain binding (see ``GBFDComputations._fd_binding``).

    Keeps the C-side :class:`FDDomainWrap` alive together with every array it
    holds by pointer (data, invC, per-row window starts). Cached on the holder
    object itself so repeated calls against the same buffers are zero-cost.
    """

    __slots__ = ("cpp_fd", "data_flat", "invc_flat", "starts",
                 "num_rows", "num_noise", "n_rfft", "windowed", "token")


class _GBGradEpsMixin:
    """Shared finite-difference step / rescaling resolution for the GB
    gradient paths (:meth:`GBFDComputations.get_ll_grad_fd`,
    :meth:`STFTGBComputations.get_ll_grad_stft`, and the swap variants).

    Same convention as ``GBWDMComputations.get_ll_grad_wdm``: supplying
    ``param_scales`` returns the gradient in rescaled coordinates
    ``eta = theta / Delta_theta`` and uses a uniform relative step
    ``eps_theta_k = param_eps_relative * Delta_theta_k``.
    """

    _DEFAULT_PARAM_EPS = (
        1.0e-25,   # amp
        2.0e-14,   # f0    (Hz)
        1.0e-21,   # fdot  (Hz/s)
        1.0e-28,   # fddot (Hz/s^2)
        1.0e-6,    # phi0
        1.0e-6,    # iota
        1.0e-6,    # psi
        1.0e-6,    # lam (or RA after convert)
        1.0e-6,    # beta (or DEC after convert)
    )

    def _default_param_eps(self, nparams=9):
        eps = self.xp.asarray(self._DEFAULT_PARAM_EPS[:nparams],
                              dtype=self.xp.float64)
        if eps.shape[0] != nparams:
            extra = self.xp.full(nparams - eps.shape[0],
                                 eps[-1].item(), dtype=self.xp.float64)
            eps = self.xp.concatenate([eps, extra])
        return eps

    def _resolve_eps_and_scales(self, nparams,
                                param_eps, param_scales, param_eps_relative):
        if param_scales is not None:
            scales = self.xp.asarray(param_scales, dtype=self.xp.float64)
            assert scales.shape[0] == nparams, (
                f"param_scales length {scales.shape[0]} != nparams {nparams}"
            )
            if param_eps is None:
                eps_theta = scales * float(param_eps_relative)
            else:
                eps_theta = self.xp.asarray(param_eps, dtype=self.xp.float64)
                assert eps_theta.shape[0] == nparams
            return eps_theta, scales

        if param_eps is None:
            eps_theta = self._default_param_eps(nparams)
        else:
            eps_theta = self.xp.asarray(param_eps, dtype=self.xp.float64)
            assert eps_theta.shape[0] == nparams, (
                f"param_eps length {eps_theta.shape[0]} != nparams {nparams}"
            )
        return eps_theta, None


class GBFDComputations(_GBGradEpsMixin, FastLISAResponseParallelModule):
    """Frequency-domain heterodyne analog of :class:`GBWDMComputations`.

    Mirrors the WDM ``get_ll_wdm`` / ``get_swap_ll_wdm`` / ``fill_global``
    surface for the sparse FD heterodyne kernel.  All inner products are
    accumulated in C using the standard lisatools FD inner product
    ``(a|b) = 4 Re sum_{c1,c2} sum_k conj(a_c1[k]) b_c2[k] invC[c1,c2][k] * df``,
    so calling :func:`lisatools.diagnostic.inner_product` on the same data /
    invC / template gives an identical answer up to floating-point round-off.
    """

    def __init__(self, fd_settings, t_ref,
                 N_sparse=256,
                 orbits=None, tdi_config=None, force_backend=None,
                 d_d=0.0, tdi_type="XYZ", nchannels=3,
                 tukey_alpha=0.0, edge_frac=0.0, t_start=None):
        """Args:
            fd_settings: :class:`lisatools.domains.FDSettings` instance
                describing the rfft grid (``N``, ``df``) and the active
                band (``ind_min`` / ``ind_max`` from ``min_freq`` /
                ``max_freq``). Mirrors ``GBWDMComputations(wdm_settings,
                t_ref, ...)`` -- the comp is CONFIG-ONLY at construction;
                data / inverse-covariance holders (an
                :class:`AnalysisContainerArray`, a single
                :class:`AnalysisContainer`, or -- for ``fill_global``
                targets -- a :class:`DomainBase` signal) are passed to
                each compute method at call time.
            t_ref: source-phase reference time in seconds.
            N_sparse: default heterodyne FFT length (power of two);
                per-call ``N_sparse=`` overrides remain available.
            orbits, tdi_config, tdi_type, d_d, force_backend: as on
                :class:`GBWDMComputations`.
            nchannels: TDI channel count of the holders this comp will
                be called with (default 3).
            tukey_alpha, edge_frac: FD-het window controls (see the
                attribute comments below).
            t_start: heterodyne start time; must equal ``t_ref`` (the
                kernels assume a unity phase factor). Default ``None``
                means ``t_ref``.
        """
        super().__init__(force_backend=force_backend)

        # ---- multi-GPU replica metadata ---------------------------------
        # Everything below pins to the CUDA device current RIGHT NOW and is
        # never migrated: ``cpp_orbits`` / ``cpp_tdi_config`` pointer fields
        # and the sparse-FD scratch. Record that device plus the constructor
        # arguments so ``lisatools.utils.devicereplicas._device_local_gb_comp``
        # can rebuild an equivalent comp inside a non-primary shard's own
        # device context. Same contract ``Orbits.args`` /
        # ``DomainSettingsBase.args`` already carry; every recorded object is
        # one this instance already holds, so nothing new reaches the
        # settings tree (pickle-safety rule).
        #
        # ``force_backend`` records the RESOLVED ``self.backend``, not the raw
        # argument: a bare ``None`` would make the replica re-resolve the
        # process-wide backend, so a ``force_backend="cpu"`` comp on a GPU
        # node would spawn cuda replicas (the defect class of ``3cf0f78``).
        from lisatools.utils.device import current_device as _current_device

        self._build_device = _current_device(self.xp)
        self._ctor_args = (fd_settings, t_ref)
        self._ctor_kwargs = dict(
            N_sparse=N_sparse, orbits=orbits, tdi_config=tdi_config,
            force_backend=self.backend, d_d=d_d, tdi_type=tdi_type,
            nchannels=nchannels, tukey_alpha=tukey_alpha,
            edge_frac=edge_frac, t_start=t_start,
        )

        from lisatools.domains import FDSettings as _FDSettings
        if not isinstance(fd_settings, _FDSettings):
            raise TypeError(
                "GBFDComputations now takes an FDSettings instance as its "
                "first argument and receives data at call time (2026-07 GB "
                "rework). The legacy constructor "
                "GBFDComputations(T, t_ref, t_start, N_sparse, df, data_fd, "
                "invC, ...) is retired: build "
                "FDSettings(N=n_rfft, df=df, min_freq=..., max_freq=...) and "
                "pass the data holder (AnalysisContainerArray / "
                "AnalysisContainer) to get_ll_fd / fill_global / "
                f"information_matrix instead. Got {type(fd_settings).__name__}."
            )
        if N_sparse < 1 or (N_sparse & (N_sparse - 1)) != 0:
            raise ValueError("N_sparse must be a power of two.")
        if t_start is None:
            t_start = t_ref
        if abs(float(t_start) - float(t_ref)) > 1e-9:
            raise ValueError("GBFDComputations requires t_start == t_ref so "
                             "the heterodyne phase factor is unity.")
        if tdi_type not in {"XYZ", "AET", "AE"}:
            raise ValueError("tdi_type must be one of 'XYZ', 'AET', 'AE'.")

        self.fd_settings = fd_settings
        self.df = float(fd_settings.df)
        self.T = 1.0 / self.df
        self.ind_min = int(fd_settings.ind_min)
        self.ind_max = int(fd_settings.ind_max)
        self.nchannels = int(nchannels)

        self.t_ref = float(t_ref)
        self.t_start = float(t_start)
        self.N_sparse = int(N_sparse)
        self.d_d = float(d_d)
        self.tdi_type = tdi_type
        # Tukey taper (scipy.signal.windows.tukey alpha) applied to the slow
        # signal before the sparse-FD FFT, mirroring rfft(Tukey*td). MUST match
        # the window used to build the data rows -- with the same alpha the FD
        # heterodyne reproduces the WDM-domain mismatch (mm ~ 1e-11); the
        # default 0.0 (rectangular) matches lisatools' unwindowed FD reference.
        self.tukey_alpha = float(tukey_alpha)
        # Edge-cut fraction (EC/Nt): zero the first/last edge_frac of the sparse
        # grid so the FD-het template analyses the SAME time region as a WDM grid
        # with min_time=EC*layer, max_time=(Nt-EC)*layer. Set this (and window the
        # data the same way) to make the FD-het off-source logL match the WDM.
        self.edge_frac = float(edge_frac)

        self.orbits = orbits
        self.tdi_config = tdi_config

    @property
    def xp(self): return self.backend.xp

    @property
    def args(self) -> tuple:
        """Positional arguments for recreating this comp (``(fd_settings, t_ref)``).

        Mirrors ``lisatools.detector.Orbits.args`` /
        ``DomainSettingsBase.args``: the per-device replica helper rebuilds
        ``type(comp)(*comp.args, **comp.kwargs)`` inside the owning device
        context so every buffer and every ``*Wrap`` pointer field is
        device-local.
        """
        return self._ctor_args

    @property
    def kwargs(self) -> dict:
        """Keyword arguments for recreating this comp (see :attr:`args`)."""
        return dict(self._ctor_kwargs)

    @property
    def orbits(self): return self._orbits
    @orbits.setter
    def orbits(self, orbit):
        if orbit is None:
            orbit = EqualArmlengthOrbits(force_backend=self.lat_backend_name())
        elif not isinstance(orbit, Orbits) and issubclass(orbit, Orbits):
            orbit = orbit(force_backend=self.lat_backend_name())
        else:
            assert isinstance(orbit, Orbits)
        self._orbits = deepcopy(orbit)
        # pycppdetector_args triggers lazy configuration if needed.
        self.cpp_orbits = self.backend.OrbitsWrap(
            *self._orbits.pycppdetector_args)

    @property
    def tdi_config(self): return self._tdi_config
    @tdi_config.setter
    def tdi_config(self, tc):
        if tc is None:
            tc = TDIConfig("1st generation", force_backend=self.lat_backend_name())
        elif isinstance(tc, str):
            tc = TDIConfig(tc, force_backend=self.lat_backend_name())
        elif not isinstance(tc, TDIConfig):
            raise ValueError("tdi_config must be TDIConfig, str, or None.")
        self._tdi_config = tc
        self.cpp_tdi_config = self.backend.TDIConfigWrap(
            *self._tdi_config.pytdiconfig_args)

    @classmethod
    def supported_backends(cls):
        return [cls._BACKEND_PREFIX + "_" + _t for _t in cls.GPU_RECOMMENDED()]

    def _prep_params(self, params, convert_to_ra_dec):
        p = self.xp.asarray(self.xp.atleast_2d(params)).copy()
        if convert_to_ra_dec:
            # Deprecated legacy path: sky coords are consumed in the
            # orbits frame directly (matching the TDI-on-the-fly handling).
            warn_deprecated_frame_conversion()
            lam = p[:, -2].copy(); beta = p[:, -1].copy()
            lam, beta = ecliptic_to_icrs(lam, beta)
            p[:, -2] = lam; p[:, -1] = beta
        return p

    # ---------- call-time data binding ------------------------------------
    #
    # The comp is config-only; every compute method takes an ``fd_holder``
    # (AnalysisContainerArray or AnalysisContainer) whose live linear
    # buffers are bound zero-copy into a per-holder FDDomainWrap. Mirrors
    # ``WDMComputationsBase._as_wdm_holder``.

    # Effective ind_max for windowed-row holders: the per-row starts already
    # restrict the analysed bins, so the absolute band bounds must not clip
    # the +/- N/2 template margins at the window edges.
    _WINDOW_IND_MAX = 2 ** 30

    def _as_fd_holder(self, fd_holder):
        """Normalise ``fd_holder`` to something exposing the flat buffers."""
        if hasattr(fd_holder, "linear_data_arr"):
            return fd_holder
        from lisatools.analysiscontainer import (
            AnalysisContainer, AnalysisContainerArray)
        if isinstance(fd_holder, AnalysisContainer):
            arr = getattr(getattr(fd_holder, "data_res_arr", None), "arr", None)
            dev = getattr(getattr(arr, "device", None), "id", None)
            gpus = None if dev is None else [int(dev)]
            return AnalysisContainerArray(fd_holder, gpus=gpus)
        raise TypeError(
            "fd_holder must be an AnalysisContainerArray or "
            f"AnalysisContainer; got {type(fd_holder).__name__}."
        )

    def _holder_starts(self, holder, num_rows):
        """Per-row absolute window-start bins ``(starts_int32, windowed)``.

        Sub-band buffers expose ``min_freq_inds`` -- a persistent int32
        store the buffer updates IN PLACE on cell swaps; binding it by
        pointer keeps the wrap current forever. Bare ACAs fall back to
        their per-container ``start_freq_ind`` (one shared global-grid
        offset per row); anything unresolvable starts at bin 0.
        """
        starts = getattr(holder, "min_freq_inds", None)
        if starts is not None:
            starts = self.xp.ascontiguousarray(starts, dtype=self.xp.int32)
            if starts.shape != (num_rows,):
                raise ValueError(
                    f"holder.min_freq_inds has shape {starts.shape}; "
                    f"expected ({num_rows},).")
            return starts, True
        sfi = getattr(holder, "start_freq_ind", None)
        try:
            starts = self.xp.ascontiguousarray(
                self.xp.asarray(sfi), dtype=self.xp.int32)
        except (TypeError, ValueError):
            starts = self.xp.zeros(num_rows, dtype=self.xp.int32)
        if starts.ndim == 0:
            starts = self.xp.full(num_rows, int(starts), dtype=self.xp.int32)
        if starts.shape != (num_rows,):
            raise ValueError(
                f"holder.start_freq_ind resolves to shape {starts.shape}; "
                f"expected ({num_rows},) or a scalar.")
        return starts, False

    def _fd_binding(self, fd_holder) -> _FDHolderBinding:
        """The :class:`FDDomainWrap` bound to this holder's live rows.

        Cached on the holder; the token guards the identity of the flat
        buffers, so in-place updates (residual fills, ``min_freq_inds``
        window moves) never invalidate it while a swapped-out array does.
        Complex parent PSDs are snapshotted to their real part (the gb_fd
        kernels consume real invC); real PSDs (sub-band buffers) bind
        zero-copy and stay live.
        """
        holder = self._as_fd_holder(fd_holder)
        if len(holder.linear_data_arr) != 1:
            raise NotImplementedError(
                "GBFDComputations is single-shard by contract. Multi-shard "
                "holders must go through the LAT shard router "
                "(lisatools.globalfit.moves.gbbands._RoutedBandEngine), "
                "which presents one per-split view per call.")
        data_flat = holder.linear_data_arr[0]
        psd_flat = holder.linear_psd_arr[0]
        num_rows = int(holder.acs_total_entries)
        n_rfft = int(data_flat.size) // (num_rows * self.nchannels)
        if num_rows * self.nchannels * n_rfft != int(data_flat.size):
            raise ValueError(
                f"holder data size {int(data_flat.size)} is not "
                f"num_rows({num_rows}) * nchannels({self.nchannels}) * "
                "n_bins.")

        token = (id(data_flat), id(psd_flat), num_rows, n_rfft,
                 self.nchannels, self.tdi_type, self.ind_min, self.ind_max,
                 float(self.df))
        b = getattr(holder, "_gb_fd_binding", None)
        if b is not None and b.token == token:
            return b

        per_noise = (self.nchannels * self.nchannels
                     if self.tdi_type == "XYZ" else self.nchannels) * n_rfft
        num_noise = int(psd_flat.size) // per_noise
        if num_noise * per_noise != int(psd_flat.size):
            raise ValueError(
                f"holder psd size {int(psd_flat.size)} is not a multiple of "
                f"the per-noise-row size {per_noise} for tdi_type="
                f"{self.tdi_type}.")

        if data_flat.dtype != self.xp.complex128:
            raise ValueError(
                "holder data rows must be complex128 (bound zero-copy into "
                f"the C-side FDDomain); got {data_flat.dtype}.")

        if self.xp.iscomplexobj(psd_flat):
            invc_flat = self.xp.ascontiguousarray(
                psd_flat.real.reshape(-1).astype(self.xp.float64))
        else:
            invc_flat = self.xp.ascontiguousarray(
                psd_flat.reshape(-1), dtype=self.xp.float64)

        starts, windowed = self._holder_starts(holder, num_rows)
        ind_min_eff, ind_max_eff = (
            (0, self._WINDOW_IND_MAX) if windowed
            else (self.ind_min, self.ind_max)
        )

        b = _FDHolderBinding()
        b.cpp_fd = self.backend.FDDomainWrap(
            data_flat.reshape(-1), invc_flat,
            n_rfft, self.nchannels, num_rows, num_noise,
            ind_min_eff, ind_max_eff, self.df,
            starts,
        )
        b.data_flat = data_flat
        b.invc_flat = invc_flat
        b.starts = starts
        b.num_rows = num_rows
        b.num_noise = num_noise
        b.n_rfft = n_rfft
        b.windowed = windowed
        b.token = token
        holder._gb_fd_binding = b
        return b

    def get_ll_fd(self, params, fd_holder, data_index=None, noise_index=None,
                  convert_to_ra_dec: Optional[bool] = None,
                  N_sparse: Optional[int] = None):
        b = self._fd_binding(fd_holder)
        p = self._prep_params(params, convert_to_ra_dec)
        num_bin = p.shape[0]
        d_h_out = self.xp.zeros(num_bin)
        h_h_out = self.xp.zeros(num_bin)
        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)
        assert int(data_index.max()) < b.num_rows
        assert int(noise_index.max()) < b.num_noise

        self.backend.GBComputationGroupWrap().gb_fd_get_ll(
            d_h_out, h_h_out,
            self.cpp_orbits, self.cpp_tdi_config, b.cpp_fd,
            p.flatten().copy(),
            data_index, noise_index,
            num_bin, 9, self.T, self.t_start, self.t_ref,
            int(N_sparse) if N_sparse is not None else self.N_sparse,
            self.nchannels,
            self.backend.TDITypeDict[self.tdi_type],
            self.tukey_alpha, self.edge_frac,
        )
        self.d_h_out = d_h_out
        self.h_h_out = h_h_out
        return -0.5 * (self.d_d + h_h_out - 2.0 * d_h_out)

    def get_swap_ll_fd(self, params_add, params_remove, fd_holder,
                       data_index=None, noise_index=None,
                       convert_to_ra_dec: Optional[bool] = None,
                       N_sparse: Optional[int] = None):
        b = self._fd_binding(fd_holder)
        pa = self._prep_params(params_add, convert_to_ra_dec)
        pr = self._prep_params(params_remove, convert_to_ra_dec)
        num_bin = pa.shape[0]
        assert pr.shape[0] == num_bin

        d_h_a = self.xp.zeros(num_bin); d_h_r = self.xp.zeros(num_bin)
        aa    = self.xp.zeros(num_bin); rr    = self.xp.zeros(num_bin)
        ar    = self.xp.zeros(num_bin)

        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)

        assert int(data_index.max()) < b.num_rows
        assert int(noise_index.max()) < b.num_noise

        self.backend.GBComputationGroupWrap().gb_fd_swap_ll(
            d_h_a, d_h_r, aa, rr, ar,
            self.cpp_orbits, self.cpp_tdi_config, b.cpp_fd,
            pa.flatten().copy(), pr.flatten().copy(),
            data_index, noise_index,
            num_bin, 9, self.T, self.t_start, self.t_ref,
            int(N_sparse) if N_sparse is not None else self.N_sparse,
            self.nchannels,
            self.backend.TDITypeDict[self.tdi_type],
            self.tukey_alpha, self.edge_frac,
        )
        like_add = -0.5 * (self.d_d + aa - 2.0 * d_h_a)
        like_rem = -0.5 * (self.d_d + rr - 2.0 * d_h_r)
        return like_add, like_rem, d_h_a, d_h_r, aa, rr, ar

    def setup_in_model(self, buffer_aca, params_ref_phys, data_index,
                       N_vals=None) -> None:
        """No-op per-source in-model setup hook (mirrors
        WDMComputationsBase.setup_in_model; the FD kernels score directly
        against the residual, no per-source preparation needed)."""
        return None

    def clear_in_model(self) -> None:
        """No-op in-model teardown hook."""
        return None

    def get_fstat_ll_fd(self, params, fd_holder, data_index=None,
                        noise_index=None,
                        convert_to_ra_dec: Optional[bool] = None):
        """F-statistic over the FD domain (Cornish & Crowder '05 basis).

        Single-template parity with :meth:`GBGPU.get_fstat_ll` and
        ``GBWDMComputations.get_fstat_ll_wdm``. The 4 basis filters share the
        binary's ``(f0, fdot, fddot, lam, beta)`` with fixed
        ``(A, iota, psi, phi0) = (2, pi/2, {0, pi/4, 0, pi/4},
        {0, pi, 3 pi/2, pi/2})``.

        Returns
        -------
        N_arr : ndarray, shape ``(num_bin, 4)``
            Per-binary ``<d | A_i>``.
        M_mat : ndarray, shape ``(num_bin, 10)``
            Per-binary upper-triangle ``<A_i | A_j>`` (i <= j), row-major
            ``[M00, M01, M02, M03, M11, M12, M13, M22, M23, M33]`` -- the
            SAME flat layout as ``get_fstat_ll_wdm``. Compute
            ``F = N^T M^{-1} N / 2`` on the Python side.

        Composed from the existing FD shared-memory kernels so the inner
        products match the FD likelihood exactly: ``N_i`` / ``M_ii`` come from
        :meth:`get_ll_fd` (``d_h`` / ``h_h``) and ``M_ij`` (i<j) from
        :meth:`get_swap_ll_fd`'s ``<A_i|A_j>`` (``ar``) cross term. A dedicated
        ``gb_fd_get_fstat_ll`` shared-memory kernel (mirroring
        ``wdm_het_get_fstat_ll_kernel``, building all 4 filters once per block)
        can replace this for throughput.
        """
        p = self._prep_params(params, convert_to_ra_dec)
        num_bin = p.shape[0]

        N_FILTERS = 4
        psi_arr  = [0.0, np.pi / 4.0, 0.0, np.pi / 4.0]
        phi0_arr = [0.0, np.pi, 3.0 * np.pi / 2.0, np.pi / 2.0]
        IDX_A, IDX_PHI0, IDX_IOTA, IDX_PSI = 0, 4, 5, 6

        def _filter(i):
            pf = p.copy()
            pf[:, IDX_A]    = 2.0
            pf[:, IDX_IOTA] = np.pi / 2.0
            pf[:, IDX_PSI]  = psi_arr[i]
            pf[:, IDX_PHI0] = phi0_arr[i]
            return pf

        def _m_idx(i, j):  # (i,j) -> flat upper-triangle index (i<=j)
            return i * N_FILTERS - (i * (i + 1)) // 2 + j

        filters = [_filter(i) for i in range(N_FILTERS)]
        N_arr = self.xp.zeros((num_bin, N_FILTERS), dtype=self.xp.float64)
        M_mat = self.xp.zeros(
            (num_bin, (N_FILTERS * (N_FILTERS + 1)) // 2), dtype=self.xp.float64)

        # Filters are already in the orbits frame; do not re-convert.
        for i in range(N_FILTERS):
            self.get_ll_fd(filters[i], fd_holder, data_index=data_index,
                           noise_index=noise_index, convert_to_ra_dec=False)
            N_arr[:, i] = self.d_h_out
            M_mat[:, _m_idx(i, i)] = self.h_h_out
            for j in range(i + 1, N_FILTERS):
                ar = self.get_swap_ll_fd(
                    filters[i], filters[j], fd_holder,
                    data_index=data_index, noise_index=noise_index,
                    convert_to_ra_dec=False)[6]
                M_mat[:, _m_idx(i, j)] = ar

        self.N_arr = N_arr
        self.M_mat = M_mat
        return N_arr, M_mat

    def _resolve_fill_target(self, templates, template_start_inds):
        """Normalise a ``fill_global`` target to its flat rows + addressing wrap.

        Accepts, per the sprint-wide call-time-holder rule:

        * :class:`AnalysisContainerArray` (incl. sub-band buffers) or a lone
          :class:`AnalysisContainer` -- templates accumulate into the
          holder's live ``linear_data_arr[0]`` rows; window starts default to
          the holder's own row starts (``min_freq_inds`` /
          ``start_freq_ind``).
        * a :class:`~lisatools.domains.DomainBase` child (e.g. ``FDSignal``)
          -- one template row written into ``domain.arr`` in place; the row
          start defaults to 0 on a full ``N``-bin grid, ``ind_min`` on an
          active-band slice.
        * a raw complex ndarray ``(num_templates, nchannels, n_bins)``
          (legacy layout) -- zeros starts by default.

        Returns ``(target_flat, cpp_fd, num_templates, n_bins,
        default_starts)``. ``cpp_fd`` only supplies row addressing to the
        fill kernel (its invC is never read), so non-holder targets get a
        throwaway wrap with a 1-element dummy invC.
        """
        from lisatools.analysiscontainer import AnalysisContainer
        from lisatools.domains import DomainBase

        if hasattr(templates, "linear_data_arr") or isinstance(
                templates, AnalysisContainer):
            b = self._fd_binding(templates)
            return b.data_flat, b.cpp_fd, b.num_rows, b.n_rfft, b.starts

        if isinstance(templates, DomainBase):
            arr = templates.arr
            if arr.ndim != 2 or arr.shape[0] != self.nchannels:
                raise ValueError(
                    f"DomainBase fill target must expose arr of shape "
                    f"({self.nchannels}, n_bins); got {arr.shape}.")
            n_bins = int(arr.shape[-1])
            start = 0 if n_bins == int(self.fd_settings.N) else self.ind_min
            default_starts = self.xp.full(1, start, dtype=self.xp.int32)
            arr_target, num_templates = arr, 1
        else:
            if templates.ndim != 3 or templates.shape[1] != self.nchannels:
                raise ValueError(
                    f"ndarray fill target must be (num_templates, "
                    f"{self.nchannels}, n_bins) complex; got "
                    f"{templates.shape}.")
            n_bins = int(templates.shape[-1])
            num_templates = int(templates.shape[0])
            default_starts = self.xp.zeros(num_templates, dtype=self.xp.int32)
            arr_target = templates

        if arr_target.dtype != self.xp.complex128:
            raise ValueError(
                f"fill target must be complex128; got {arr_target.dtype}.")
        if not arr_target.flags["C_CONTIGUOUS"]:
            raise ValueError(
                "fill target must be C-contiguous (the kernel accumulates "
                "into it in place).")

        # Explicit per-row starts signal windowed rows; the band bounds must
        # not clip the +/- N/2 template margins inside those windows. The
        # default (whole-grid rows) keeps the settings' active-band clip.
        starts = (default_starts if template_start_inds is None
                  else self.xp.ascontiguousarray(
                      template_start_inds, dtype=self.xp.int32))
        ind_min_eff, ind_max_eff = (
            (self.ind_min, self.ind_max) if template_start_inds is None
            else (0, self._WINDOW_IND_MAX)
        )
        target_flat = arr_target.reshape(-1)
        cpp_fd = self.backend.FDDomainWrap(
            target_flat, self.xp.zeros(1, dtype=self.xp.float64),
            n_bins, self.nchannels, num_templates, 1,
            ind_min_eff, ind_max_eff, self.df,
            starts,
        )
        # The wrap holds `starts` by pointer; keep the pair alive together.
        self._last_fill_wrap = (cpp_fd, starts, target_flat)
        return target_flat, cpp_fd, num_templates, n_bins, default_starts

    def fill_global(self, params, templates, data_index=None, factors=None,
                    convert_to_ra_dec: Optional[bool] = None,
                    N_sparse: Optional[int] = None,
                    template_start_inds=None):
        p = self._prep_params(params, convert_to_ra_dec)
        num_bin = p.shape[0]
        # Empty batch (e.g. a sub-band cell with no live sources): nothing
        # to accumulate.
        if num_bin == 0 or p.size == 0:
            return
        (target_flat, cpp_fd, num_templates, n_bins,
         default_starts) = self._resolve_fill_target(
            templates, template_start_inds)
        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if factors is None:
            factors = self.xp.ones(num_bin, dtype=float)
        else:
            factors = self.xp.asarray(factors, dtype=float)
        assert int(data_index.max()) < num_templates

        if template_start_inds is None:
            template_start_inds = default_starts
        else:
            template_start_inds = self.xp.ascontiguousarray(
                template_start_inds, dtype=self.xp.int32)
            assert template_start_inds.shape == (num_templates,)

        self.backend.GBComputationGroupWrap().gb_fd_fill_global(
            target_flat,
            self.cpp_orbits, self.cpp_tdi_config, cpp_fd,
            p.flatten().copy(), data_index, factors,
            template_start_inds,
            num_bin, 9, self.T, self.t_start, self.t_ref,
            int(N_sparse) if N_sparse is not None else self.N_sparse,
            self.nchannels,
            self.tukey_alpha, self.edge_frac,
        )

    # ------------------------------------------------------------------
    # Chain-rule gradients of gb_fd_get_ll / gb_fd_swap_ll
    #
    # Mirrors GBWDMComputations.get_ll_grad_wdm / get_swap_ll_grad_wdm at the
    # API surface: same _DEFAULT_PARAM_EPS table, same _resolve_eps_and_scales
    # logic (param_eps + param_scales + param_eps_relative) — both shared with
    # STFTGBComputations via _GBGradEpsMixin.
    # ------------------------------------------------------------------
    def get_ll_grad_fd(self, params, fd_holder,
                       param_eps=None,
                       param_scales=None,
                       param_eps_relative=1.0e-6,
                       data_index=None, noise_index=None,
                       convert_to_ra_dec: Optional[bool] = None):
        """Chain-rule gradient of :meth:`get_ll_fd`.

        See :meth:`GBWDMComputations.get_ll_grad_wdm` for the meaning of
        ``param_scales`` / ``param_eps_relative``: with ``param_scales``
        provided the returned gradient is in rescaled coordinates
        ``eta_k = theta_k / Delta_theta_k`` and the kernel uses a uniform FD
        step ``eps_theta_k = param_eps_relative * Delta_theta_k``.

        Returns
        -------
        grad : (num_bin, nparams) xp.ndarray
            ``dL/dtheta_k`` (default) or ``dL/d(eta_k)`` when
            ``param_scales`` is supplied.
        """
        b = self._fd_binding(fd_holder)
        p = self._prep_params(params, convert_to_ra_dec)
        num_bin, nparams = p.shape

        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)

        eps_theta, scales = self._resolve_eps_and_scales(
            nparams, param_eps, param_scales, param_eps_relative,
        )

        grad_out = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        self.backend.GBComputationGroupWrap().gb_fd_get_ll_grad(
            grad_out,
            self.cpp_orbits, self.cpp_tdi_config, b.cpp_fd,
            p.flatten().copy(),
            data_index, noise_index,
            eps_theta,
            num_bin, nparams, self.T, self.t_start, self.t_ref,
            self.N_sparse, self.nchannels,
            self.backend.TDITypeDict[self.tdi_type],
        )
        grad = grad_out.reshape(num_bin, nparams)
        if scales is not None:
            grad = grad * scales[None, :]
        return grad

    def get_swap_ll_grad_fd(self, params_add, params_remove, fd_holder,
                            param_eps_add=None, param_eps_remove=None,
                            param_scales_add=None, param_scales_remove=None,
                            param_eps_relative=1.0e-6,
                            data_index=None, noise_index=None,
                            convert_to_ra_dec: Optional[bool] = None):
        """Chain-rule gradient of :meth:`get_swap_ll_fd`.

        Returns ``(grad_add, grad_remove)``, the per-binary derivatives of
        ``ll_diff = L(after swap) - L(before swap)`` with respect to
        ``theta_add`` and ``theta_remove`` respectively.  Rescaling
        semantics match :meth:`get_ll_grad_fd`.
        """
        b = self._fd_binding(fd_holder)
        pa = self._prep_params(params_add, convert_to_ra_dec)
        pr = self._prep_params(params_remove, convert_to_ra_dec)
        assert pa.shape == pr.shape, (
            f"params_add {pa.shape} != params_remove {pr.shape}"
        )
        num_bin, nparams = pa.shape

        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)

        eps_theta_add, scales_add = self._resolve_eps_and_scales(
            nparams, param_eps_add, param_scales_add, param_eps_relative,
        )
        eps_theta_remove, scales_remove = self._resolve_eps_and_scales(
            nparams, param_eps_remove, param_scales_remove, param_eps_relative,
        )

        grad_add_out    = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        grad_remove_out = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        self.backend.GBComputationGroupWrap().gb_fd_swap_ll_grad(
            grad_add_out, grad_remove_out,
            self.cpp_orbits, self.cpp_tdi_config, b.cpp_fd,
            pa.flatten().copy(), pr.flatten().copy(),
            data_index, noise_index,
            eps_theta_add, eps_theta_remove,
            num_bin, nparams, self.T, self.t_start, self.t_ref,
            self.N_sparse, self.nchannels,
            self.backend.TDITypeDict[self.tdi_type],
        )
        grad_add = grad_add_out.reshape(num_bin, nparams)
        grad_remove = grad_remove_out.reshape(num_bin, nparams)
        if scales_add is not None:
            grad_add = grad_add * scales_add[None, :]
        if scales_remove is not None:
            grad_remove = grad_remove * scales_remove[None, :]
        return grad_add, grad_remove

    def information_matrix(self, params, fd_holder, inds=None,
                           param_eps=None, param_scales=None,
                           param_eps_relative=1.0e-6,
                           easy_central_difference: bool = False,
                           noise_index=None,
                           convert_to_ra_dec: Optional[bool] = None,
                           batch_size: Optional[int] = None):
        """Per-source Fisher information matrix over the FD domain.

        Single-template parity with ``GBGPU.information_matrix`` (Python path):
        the waveform derivative ``dh/dtheta_i`` is built by central differences
        of the on-the-fly FD template (2nd order by default; 1st order with
        ``easy_central_difference=True``) and folded into the FD inner product

        ``Gamma_ij = 4 df Re sum_k dh_i^*(k) invC(k) dh_j(k)``

        which is exactly the normalization ``GBGPU.information_matrix`` uses
        (``4 df einsum(dh*, invC, dh)``; XYZ uses the full cross-channel invC,
        AE/AET the per-channel diagonal). Per-parameter steps reuse the same
        ``_resolve_eps_and_scales`` table as :meth:`get_ll_grad_fd`; passing
        ``param_scales`` returns the matrix in rescaled coordinates
        ``eta = theta / Delta_theta`` (``Gamma_eta = S Gamma_theta S``).

        Args:
            params: ``(num_bin, nparams)`` GB parameters (1D auto-promoted).
            fd_holder: the data holder (:class:`AnalysisContainerArray` or
                :class:`AnalysisContainer`) whose inverse-covariance rows
                (keyed by ``noise_index``) the derivative templates are
                contracted against. The ``dh`` workspace rows share the
                holder rows' window starts so both sides of the contraction
                are bin-aligned.
            inds: parameter indices to include (default all ``nparams``).
            param_eps / param_scales / param_eps_relative: finite-difference
                steps, mirroring :meth:`get_ll_grad_fd`.
            easy_central_difference: 1st-order derivative when ``True``.
            noise_index: per-binary index into the invC slabs.
            batch_size: source-batch size to bound the ``dh`` workspace
                (default: all sources at once).

        Returns:
            ``(num_bin, num_derivs, num_derivs)`` real Fisher matrices.
        """
        b = self._fd_binding(fd_holder)
        n_rfft = b.n_rfft
        invc_rows = b.invc_flat.reshape(
            (b.num_noise, self.nchannels, self.nchannels, n_rfft)
            if self.tdi_type == "XYZ"
            else (b.num_noise, self.nchannels, n_rfft)
        )

        p = self._prep_params(params, convert_to_ra_dec)
        num_bin, nparams = p.shape
        if inds is None:
            inds = list(range(nparams))
        else:
            inds = [int(i) for i in self.xp.asarray(inds).tolist()]
        num_derivs = len(inds)

        eps_theta, scales = self._resolve_eps_and_scales(
            nparams, param_eps, param_scales, param_eps_relative,
        )

        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)
        assert int(noise_index.max()) < b.num_noise

        if batch_size is None or batch_size <= 0:
            batch_size = num_bin

        info = self.xp.zeros((num_bin, num_derivs, num_derivs),
                             dtype=self.xp.float64)

        def _templates(pp, row_starts):
            nb = pp.shape[0]
            buf = self.xp.zeros((nb, self.nchannels, n_rfft),
                                dtype=complex)
            self.fill_global(
                pp, buf,
                data_index=self.xp.arange(nb, dtype=self.xp.int32),
                template_start_inds=row_starts,
            )
            return buf

        for s in range(0, num_bin, batch_size):
            e = min(s + batch_size, num_bin)
            pb = p[s:e]
            nb = e - s
            # dh rows must share the window offset of the invC rows they
            # are contracted with below.
            row_starts = self.xp.ascontiguousarray(
                b.starts[noise_index[s:e]], dtype=self.xp.int32)
            dh = self.xp.zeros(
                (nb, num_derivs, self.nchannels, n_rfft), dtype=complex)
            for di, ind in enumerate(inds):
                ei = float(eps_theta[ind])
                up1 = pb.copy(); up1[:, ind] += ei
                dn1 = pb.copy(); dn1[:, ind] -= ei
                h_up1 = _templates(up1, row_starts)
                h_dn1 = _templates(dn1, row_starts)
                if easy_central_difference:
                    dh[:, di] = (h_up1 - h_dn1) / (2.0 * ei)
                else:
                    up2 = pb.copy(); up2[:, ind] += 2.0 * ei
                    dn2 = pb.copy(); dn2[:, ind] -= 2.0 * ei
                    h_up2 = _templates(up2, row_starts)
                    h_dn2 = _templates(dn2, row_starts)
                    dh[:, di] = (
                        -h_up2 + h_dn2 + 8.0 * (h_up1 - h_dn1)
                    ) / (12.0 * ei)

            invc = invc_rows[noise_index[s:e]]
            if self.tdi_type == "XYZ":
                # dh: (b, i, c, k); invC: (b, c, d, k)
                info[s:e] = (4.0 * self.df * self.xp.einsum(
                    "bick,bcdk,bjdk->bij", dh.conj(), invc, dh)).real
            else:
                # invC diagonal in channels: (b, c, k)
                info[s:e] = (4.0 * self.df * self.xp.einsum(
                    "bick,bjck,bck->bij", dh.conj(), dh, invc)).real

        if scales is not None:
            scales_sel = self.xp.asarray([scales[i] for i in inds],
                                         dtype=self.xp.float64)
            info = info * scales_sel[None, :, None] * scales_sel[None, None, :]
        return info


#: Responses of :class:`STFTGBComputations`; the first is the default.
STFT_RESPONSES = ("tdi_on_the_fly", "dffr")


class _ResponseDefault:
    """Type of :data:`RESPONSE_DEFAULT`; the repr keeps signatures readable."""

    def __repr__(self):
        return "RESPONSE_DEFAULT"


#: Default ``linear_envelope`` of the gradient and Fisher methods of :class:`STFTGBComputations`:
#: ``False`` for the TDI-on-the-fly response, the bound group's setting for DFFR.
RESPONSE_DEFAULT = _ResponseDefault()


class STFTGBComputations(_GBGradEpsMixin, FastLISAResponseParallelModule):
    """Source-side STFT/Fresnel-domain GB likelihood (Fresnel transform path).

    On-the-fly analog of :class:`GBFDComputations` / :class:`GBWDMComputations`
    for the STFT (Fresnel) domain. Routes through the ``gb_stft_{get_ll,
    fill_global}`` kernels on the backend (templated
    ``stft_*_impl<GBTDIonTheFly>`` in LAT's ``lat_stft_kernels.hh``), reusing the
    ``STFTFresnel`` / ``STFTDomain`` device primitives. The domain objects
    (``cpp_fresnel`` / ``cpp_domain``) and the ``<d|d>`` term are taken from a
    ``lisatools.domaincomputation.STFTComputationGroup``.

    Param order (matches ``GBTDIonTheFly``):
        ``(amp, f0, fdot, fddot, phi0, iota, psi, lam, beta)`` -- 9 params.

    ``freq_from_tdi_phase`` (default ``True``) derives the per-bin Fresnel chirp
    frequency / rate from the TDI phase, so the LISA orbital Doppler (whose rate
    typically exceeds the astrophysical fdot) is included; set ``False`` to
    recover the legacy astrophysical-``get_f``/``get_fdot`` behaviour.

    ``response`` selects how the pixels are computed: ``"dffr"`` (default), the Direct Fast
    Fresnel Response, through the ``gb_dffr_*`` kernels on the kinematics table of the bound
    group (``cpp_kinematics``), or ``"tdi_on_the_fly"``, the response described above. DFFR
    takes ``first_order_delays``, which the TDI-on-the-fly response ignores: ``True`` (the default)
    carries every light travel time to first order across a segment; ``False`` holds them
    constant. It computes the XYZ channels only, needs the 1st or 2nd generation combinations of 
    ``TDIConfig``, and does not read ``T``, ``window_factor``, ``freq_from_tdi_phase``, ``use_midpoint`` or the Fisher's ``astro_track``.
    ``time_node_degree`` (DFFR only) switches on the time nodes (LAT's ``lat_dffr_chebyshev_nodes.hh``):
    ``get_ll_stft``, ``fill_global_stft``, ``get_fstat_terms_stft`` and the analytic ``information_matrix``
    interpolate the windowed transforms of DFFR in time between the Chebyshev node segments of panels of at most
    ``time_node_panel_days``. ``None`` (the default) keeps the direct response; an integer is the degree of the
    interpolant; ``"auto"`` gives each source the calibrated layout of the f0 class of its card
    (``_TIME_NODE_AUTO``) below ``time_node_f0_limit`` and the direct response from that f0 on (``None``, the
    default, is 10 mHz; ``math.inf`` lifts it). Those methods take ``time_nodes=False`` to run the direct response
    for one call.
    Usage and limits: ``docs/response/dffr/README.md`` in lisa-analysis-tools.
    """

    _BACKEND_PREFIX = "gbgpu"
    # * Segment rows per pass of the two-template DFFR kernels (swap, its gradient, the
    # * F-statistic) on the GPU: the warp size. The CPU uses one row whatever this says. The
    # * kernels are also built for 16 rows, which were 5 % to 17 % slower at 10 000 sources on an
    # * A100 (2026-10-21) and pay only with a register cap that was left out.
    _DFFR_ROWS_PER_PASS = 32
    # * Segment rows per pass of the DFFR Fisher matrix on the GPU: two blocks per SM on an A100.
    # * The kernel is also built for 8 rows: 0.54 to 0.93 of the time below 100 sources and 1.25
    # * to 1.32 times from 1000 (2026-10-21); a choice by batch size would need the SM count at
    # * launch. The CPU uses one row.
    _DFFR_FISHER_ROWS_PER_PASS = 4
    # * Segment rows per pass of the analytic DFFR Fisher matrix on the GPU, 16 or 32; the CPU uses one row.
    _DFFR_ANALYTIC_ROWS_PER_PASS = 32
    # * Rows per pass of the analytic Fisher matrix with time nodes: a panel's node sums fit in shared memory next to
    # * the tables of 16 rows, which keeps two blocks per SM at degree 8 and 12 side bins.
    _DFFR_ANALYTIC_NODE_ROWS_PER_PASS = 16
    #: Device memory that the derivative tables of one analytic DFFR Fisher call may take [bytes]; a larger batch runs
    #: in chunks. The buffer is taken per call and released when the call returns, never cached.
    # * Sized so that two years of data run in a few chunks: fewer, larger chunks cost less time, and a call takes no
    # * more than its batch needs.
    # ! The GB move computes its Fisher matrices while its band buffers hold the card, so the tables come out of the
    # ! headroom those buffers leave (gbbands STFT_BATCH_HEADROOM_BYTES, 8 GiB): raise both together.
    _DFFR_ANALYTIC_TABLE_BYTES = 4 * 2**30
    # * The guard of a launch lives in the last bytes of the table buffer: DFFR_ANALYTIC_GUARD_BYTES of LAT's
    # * lat_dffr_analytic_fisher.hh, in float64 values.
    _DFFR_ANALYTIC_GUARD_VALUES = 2

    def __init__(self, stft_comps, T, t_ref=0.0, orbits=None, tdi_config=None,
                 force_backend=None, n_side_bins=12, window_factor=1.0,
                 freq_from_tdi_phase=True, window_alpha=None, use_midpoint=None,
                 linear_envelope=True, response="dffr", first_order_delays=True, time_node_degree=None,
                 time_node_panel_days=96.0, time_node_f0_limit=None):
        super().__init__(force_backend=force_backend)
        if response not in STFT_RESPONSES:
            raise ValueError(f"response must be one of {STFT_RESPONSES}, got {response!r}.")
        # * Set before the tdi_config setter below, which checks the TDI generation for DFFR.
        self.response = response
        self.first_order_delays = bool(first_order_delays)
        self.time_node_degree, self.time_node_panel_days = self._check_time_node_settings(
            time_node_degree, time_node_panel_days)
        self.time_node_f0_limit = self._check_time_node_f0_limit(time_node_f0_limit)
        self._time_node_occupancy_checked = {}  # layouts whose block fit was checked
        if response == "dffr":
            # ? A bound group is checked here to fail early; the kernels check every call.
            tdi_type = getattr(stft_comps, "tdi_type", None)
            if tdi_type is not None and tdi_type != "XYZ":
                raise ValueError(
                    f"response='dffr' computes the XYZ channels; the bound group holds {tdi_type}.")

        # ---- multi-GPU replica metadata ---------------------------------
        # ``cpp_orbits`` / ``cpp_tdi_config`` are built below on whatever CUDA
        # device is current RIGHT NOW and are never migrated. The STFT engine
        # already dispatches per ACA split inside the owning device context
        # (``STFTBandLikelihoodEngine._split_plan``), so on a multi-GPU run a
        # non-primary shard launches kernels that dereference these
        # primary-device pointers -- a peer-access tax with P2P, an illegal
        # access without it. Recording the build device and the constructor
        # arguments lets ``lisatools.utils.devicereplicas._device_local_gb_comp``
        # rebuild a device-local twin per shard.
        #
        # ``stft_comps`` is recorded as passed, but is NOT the device-critical
        # state: the engine rebinds ``gb_stft_comp.stft_comps =
        # buffer_aca.cpp_splits[s]`` on every call, so each shard already gets
        # its own split's group. ``force_backend`` records the RESOLVED
        # ``self.backend`` so a replica cannot re-resolve the process-wide
        # backend (the ``3cf0f78`` defect class).
        from lisatools.utils.device import current_device as _current_device

        self._build_device = _current_device(self.xp)
        self._ctor_args = (stft_comps, T)
        self._ctor_kwargs = dict(
            t_ref=t_ref, orbits=orbits, tdi_config=tdi_config,
            force_backend=self.backend, n_side_bins=n_side_bins,
            window_factor=window_factor,
            freq_from_tdi_phase=freq_from_tdi_phase,
            window_alpha=window_alpha, use_midpoint=use_midpoint,
            linear_envelope=linear_envelope, response=response,
            first_order_delays=first_order_delays, time_node_degree=time_node_degree,
            time_node_panel_days=time_node_panel_days, time_node_f0_limit=time_node_f0_limit,
        )

        self.stft_comps = stft_comps
        self.T = float(T)
        self.t_ref = float(t_ref)
        self.n_side_bins = int(n_side_bins)
        # window_factor acts ONLY on the unwindowed (window_alpha == 0) Fresnel
        # path; once the bound group's STFTFresnel has window_alpha > 0 it is
        # intentionally ignored (see domains.cu::get_fourier_value).
        self.window_factor = float(window_factor)
        self.freq_from_tdi_phase = bool(freq_from_tdi_phase)
        # The per-segment window/anchoring live on the bound group's
        # STFTFresnel (set via domain_group_kwargs), NOT on this comp. Passing
        # window_alpha / use_midpoint here is an optional cross-check so the
        # two surfaces cannot drift silently.
        for _name, _val in (("window_alpha", window_alpha),
                            ("use_midpoint", use_midpoint),
                            ("linear_envelope", linear_envelope)):
            if _val is not None:
                _group_val = getattr(stft_comps, _name, None)
                if _group_val is not None and _group_val != _val:
                    raise ValueError(
                        f"STFTGBComputations({_name}={_val!r}) does not match "
                        f"the bound computation group's {_name}={_group_val!r} "
                        "(set via its domain_group_kwargs) -- the evaluator "
                        "would model a different window/anchoring than the "
                        "data STFT was built with.")
        self.window_alpha = window_alpha
        self.use_midpoint = use_midpoint
        self.linear_envelope = linear_envelope
        self.orbits = orbits
        self.tdi_config = tdi_config

    @property
    def xp(self): return self.backend.xp

    @property
    def num_params(self): return 9

    @property
    def args(self) -> tuple:
        """Positional arguments for recreating this comp (``(stft_comps, T)``).

        See :attr:`GBFDComputations.args`. Note the engine rebinds
        :attr:`stft_comps` per call, so a replica's recorded group is only a
        construction-time placeholder.
        """
        return self._ctor_args

    @property
    def kwargs(self) -> dict:
        """Keyword arguments for recreating this comp (see :attr:`args`)."""
        return dict(self._ctor_kwargs)

    @property
    def stft_comps(self): return self._stft_comps
    @stft_comps.setter
    def stft_comps(self, sc): self._stft_comps = sc

    @property
    def orbits(self): return self._orbits
    @orbits.setter
    def orbits(self, orbit):
        if orbit is None:
            orbit = EqualArmlengthOrbits(force_backend=self.lat_backend_name())
        elif not isinstance(orbit, Orbits) and issubclass(orbit, Orbits):
            orbit = orbit(force_backend=self.lat_backend_name())
        else:
            assert isinstance(orbit, Orbits)
        self._orbits = deepcopy(orbit)
        if not self._orbits.configured:
            self._orbits.configure(linear_interp_setup=True)
        self.cpp_orbits = self.backend.OrbitsWrap(*self._orbits.pycppdetector_args)

    @property
    def tdi_config(self): return self._tdi_config
    @tdi_config.setter
    def tdi_config(self, tc):
        if tc is None:
            tc = TDIConfig("1st generation", force_backend=self.lat_backend_name())
        elif isinstance(tc, str):
            tc = TDIConfig(tc, force_backend=self.lat_backend_name())
        elif not isinstance(tc, TDIConfig):
            raise ValueError("tdi_config must be TDIConfig, str, or None.")
        # ! DFFR has closed forms for the stock combinations only, so any other must fail here.
        # * Kept, because TDIConfig.generation compares the combinations on every read.
        generation = tc.generation
        if self.response == "dffr" and generation not in (1, 2):
            raise ValueError(
                "response='dffr' needs the combinations of TDIConfig('1st generation') or "
                "('2nd generation'); this TDIConfig holds others.")
        self._tdi_generation = generation
        self._tdi_config = tc
        self.cpp_tdi_config = self.backend.TDIConfigWrap(*self._tdi_config.pytdiconfig_args)

    @classmethod
    def supported_backends(cls):
        return [cls._BACKEND_PREFIX + "_" + _t for _t in cls.GPU_RECOMMENDED()]

    def _prep_params(self, params):
        return self.xp.asarray(self.xp.atleast_2d(params)).copy()

    def _derivative_envelope(self, linear_envelope):
        """``linear_envelope`` of a gradient or Fisher call, with :data:`RESPONSE_DEFAULT` resolved.

        The default is ``False`` for the TDI-on-the-fly response, whose slope comes from the TDI
        stencil and adds its rounding to the differences, and ``None`` (the bound group's
        setting) for DFFR, whose slopes are closed forms in the source parameters.
        """
        if linear_envelope is RESPONSE_DEFAULT:
            return None if self.response == "dffr" else False
        return linear_envelope

    def _dffr_grid(self, group):
        """Kinematics table, Fresnel object and domain of ``group`` for the ``gb_dffr_*`` kernels."""
        cpp_kinematics = getattr(group, "cpp_kinematics", None)
        if cpp_kinematics is None:
            raise TypeError(
                "response='dffr' reads the kinematics table of the bound group, which "
                f"{type(group).__name__} does not provide (cpp_kinematics(cpp_orbits)).")
        return cpp_kinematics(self.cpp_orbits), group.cpp_fresnel, group.cpp_domain

    def _dffr_settings(self, linear_envelope, group, n_side_bins=None):
        """The settings arguments of the ``gb_dffr_*`` kernels, from ``t_ref`` to the delays.

        The envelope is a kernel argument, so ``True`` and ``False`` apply exactly, without the
        evaluator swap of :meth:`_envelope_context`; ``None`` takes the group's setting, read as
        that method reads it. ``n_side_bins`` replaces the comp's side bins for one call.
        """
        if linear_envelope is None:
            linear_envelope = getattr(group, "linear_envelope", self.linear_envelope)
        side_bins = self.n_side_bins if n_side_bins is None else int(n_side_bins)
        return (self.t_ref, side_bins, self._tdi_generation,
                bool(linear_envelope), self.first_order_delays)

    #: Tolerance of the panel estimate of the time nodes: a panel takes its nodes only where the leading Chebyshev
    #: coefficient of its channels stays below this fraction of their largest value at the nodes.
    _TIME_NODE_TOLERANCE = 1.0e-6
    #: Bins added on each side of the union of the bands of a panel's node segments.
    _TIME_NODE_GUARD_BINS = 1
    # * The layouts of time_node_degree="auto" per card: (upper f0 bound [Hz], degree, longest panel [days]) per f0
    # * class. Per class the layout of least time that keeps its panels on the nodes, with one ladder step of margin at
    # * each bound. Degree 9 and more costs a block per SM on an A100 (164 kB of shared memory per SM), not on an H100
    # * (228 kB).
    _TIME_NODE_AUTO = {
        "a100": ((10.0e-3, 8, 128.0), (25.0e-3, 8, 96.0), (math.inf, 8, 64.0)),
        "h100": ((10.0e-3, 10, 192.0), (25.0e-3, 8, 96.0), (math.inf, 12, 128.0)),
    }
    #: Standard f0 [Hz] from which a source of "auto" takes the direct response (``time_node_f0_limit``).
    # ! Temporary: above 10 mHz the classes were calibrated on slow chirps and at 10 000 sources per call. The fast
    # ! chirps that the GB prior admits there leave their panels, and a call of a few sources then pays the node
    # ! stage and one launch per class. The classes above the limit stay in the table for a later calibration.
    _TIME_NODE_AUTO_F0_LIMIT = 10.0e-3

    def _check_time_node_settings(self, degree, panel_days):
        """The time-node settings of the comp, checked: degree None (off), "auto" or an integer from 1; the kernels
        check the rest of the layout against the grid at the first call."""
        if degree is None:
            return None, float(panel_days)
        if self.response != "dffr":
            raise ValueError("time_node_degree needs response='dffr'.")
        if isinstance(degree, str) and degree == "auto":
            return degree, float(panel_days)
        if isinstance(degree, (bool, str)) or not isinstance(degree, (int, np.integer)) or degree < 1:
            raise ValueError(f"time_node_degree must be None, 'auto' or an integer from 1, got {degree!r}.")
        if not float(panel_days) > 0.0:
            raise ValueError(f"time_node_panel_days must be positive, got {panel_days!r}.")
        return int(degree), float(panel_days)

    def _check_time_node_f0_limit(self, f0_limit):
        """The f0 limit of the time nodes of "auto" [Hz], checked; None takes the standard."""
        if f0_limit is None:
            return float(self._TIME_NODE_AUTO_F0_LIMIT)
        if isinstance(f0_limit, (bool, str)) or not float(f0_limit) > 0.0:
            raise ValueError(f"time_node_f0_limit must be a positive frequency in Hz or None, got {f0_limit!r}.")
        return float(f0_limit)

    def set_time_node_f0_limit(self, f0_limit):
        """Replace the f0 limit of the time nodes of "auto" [Hz] on this comp, for example by a band edge of a run.

        The recorded constructor arguments take the value too, so a device replica built after the call holds it; a
        replica built before the call needs its own call.
        """
        self.time_node_f0_limit = self._check_time_node_f0_limit(f0_limit)
        self._ctor_kwargs["time_node_f0_limit"] = self.time_node_f0_limit

    def _time_node_auto_classes(self):
        """``(upper f0 bound [Hz], layout)`` per class of "auto" on the current card, in increasing f0: the classes of
        the table below ``time_node_f0_limit``, then layout None (the direct response) from the limit on."""
        cuda = getattr(self.xp, "cuda", None)
        major = int(cuda.Device().compute_capability) // 10 if cuda is not None else 8
        limit = self.time_node_f0_limit
        classes, lower_bound = [], 0.0
        for bound, degree, panel_days in self._TIME_NODE_AUTO["h100" if major >= 9 else "a100"]:
            if lower_bound >= limit:
                break
            classes.append((min(bound, limit), (degree, panel_days)))
            lower_bound = bound
        if limit < math.inf:
            classes.append((math.inf, None))
        return classes

    def _time_node_classes(self, params, time_nodes):
        """``(layout, rows)`` per class of a call: layout ``(degree, panel_days)``, or None for the direct response;
        rows None for the whole batch. No entry: the whole batch takes the direct response (``time_nodes=False``, no
        time nodes on the comp, or every source at or above the limit of "auto"). With ``"auto"`` each source takes
        the calibrated layout of its f0 (column 1) on the current card, below ``time_node_f0_limit``."""
        if time_nodes is not None and time_nodes is not False:
            raise ValueError(f"time_nodes per call is None (the comp's setting) or False (off), got {time_nodes!r}.")
        if time_nodes is False or self.time_node_degree is None:
            return []
        if self.time_node_degree != "auto":
            return [((self.time_node_degree, self.time_node_panel_days), None)]
        xp = self.xp
        classes = self._time_node_auto_classes()
        bounds = [bound for bound, _ in classes[:-1]]
        frequencies = xp.asarray(params[:, 1], dtype=xp.float64)
        if int(frequencies.size) == 0:
            return []
        # * Most calls hold one class: two reads decide it, and the batch then runs as it is, without a gather.
        # ? A NaN among the frequencies fails the comparison and takes the split below, which sorts it last.
        lowest, highest = float(frequencies.min()), float(frequencies.max())
        if lowest <= highest:
            first, last = bisect.bisect_right(bounds, lowest), bisect.bisect_right(bounds, highest)
            if first == last:
                layout = classes[first][1]
                return [] if layout is None else [(layout, None)]
        class_of_row = xp.searchsorted(xp.asarray(bounds, dtype=xp.float64), frequencies, side="right")
        groups = []
        for index, (_, layout) in enumerate(classes):
            rows = xp.nonzero(class_of_row == index)[0]
            if int(rows.size) > 0:
                groups.append((layout, rows))
        return groups

    def _time_node_layout(self, method):
        """``(degree, panel_days)`` of a method that runs one layout on the whole batch: the comp's."""
        if self.time_node_degree is None:
            raise ValueError(f"{method} needs time nodes on the comp (time_node_degree).")
        if self.time_node_degree == "auto":
            raise ValueError(f"{method} takes one layout, not the classes of 'auto'.")
        return self.time_node_degree, self.time_node_panel_days

    def _time_node_numbers(self, layout):
        """The four numbers the kernels build a layout from, ``(degree, panel_days, tolerance, guard_bins)``; degree 0
        runs the direct response."""
        if layout is None:
            return (0, 0.0, 0.0, 0)
        degree, panel_days = layout
        return (int(degree), float(panel_days), float(self._TIME_NODE_TOLERANCE), int(self._TIME_NODE_GUARD_BINS))

    def _time_node_sizes(self, group, layout, side_bins=None):
        """``(num_panels, node sums per source, arena bytes, blocks per SM)`` of a layout on the grid of ``group``."""
        sizes = self.backend.GBComputationGroupWrap().gb_dffr_time_nodes_sizes(
            *self._dffr_grid(group), self.num_params, *self._dffr_settings(None, group, side_bins),
            *self._time_node_numbers(layout))
        return tuple(int(value) for value in sizes)

    def _dffr_analytic_tables(self, grid, inds, eps, num_bin, nparams, num_derivs, settings, rows_per_pass=None):
        """Buffer of the analytic Fisher tables (float64) for the chunk of sources that _DFFR_ANALYTIC_TABLE_BYTES
        holds, at least one source and at most the batch, plus the guard values; rows_per_pass None takes the comp's."""
        kinematics, fresnel, domain = grid
        source_bytes = int(self.backend.GBComputationGroupWrap().gb_dffr_analytic_table_bytes(
            kinematics, fresnel, domain, inds, eps, nparams, num_derivs, *settings,
            self._DFFR_ANALYTIC_ROWS_PER_PASS if rows_per_pass is None else rows_per_pass))
        chunk = max(1, min(num_bin, int(self._DFFR_ANALYTIC_TABLE_BYTES) // source_bytes))
        return self.xp.empty(chunk * source_bytes // 8 + self._DFFR_ANALYTIC_GUARD_VALUES, dtype=self.xp.float64)

    #: Device memory that the scratch of one time-node call may take [bytes]; a larger batch runs in chunks.
    # * Sized so that two years of data run in a few chunks; a call takes no more than its batch needs.
    # ! It comes out of the headroom of gbbands' band buffers (STFT_BATCH_HEADROOM_BYTES, 8 GiB): raise both together.
    _TIME_NODE_SCRATCH_BYTES = 2 ** 31

    def _time_node_arguments(self, layout, num_bin):
        """The time-node arguments of get_ll, fill_global and the F-statistic: the numbers of ``layout`` and the scratch
        of the node kernel for a chunk of the batch, the most sources whose scratch fits _TIME_NODE_SCRATCH_BYTES; the
        direct response with empty scratch for ``layout`` None."""
        xp = self.xp
        if layout is None:
            empty_int = xp.empty(0, dtype=xp.int32)
            return (*self._time_node_numbers(None), xp.empty(0, dtype=xp.complex128), empty_int, empty_int,
                    empty_int, xp.empty(0, dtype=xp.float64), 0)
        self._check_time_node_occupancy(layout)
        num_panels, sums, _, _ = self._time_node_sizes(self.stft_comps, layout)
        bytes_per_source = 16 * sums + 20 * num_panels
        chunk = int(max(1, min(num_bin, self._TIME_NODE_SCRATCH_BYTES // bytes_per_source)))
        decisions = chunk * num_panels
        return (*self._time_node_numbers(layout), xp.empty(chunk * sums, dtype=xp.complex128),
                xp.empty(decisions, dtype=xp.int32), xp.empty(decisions, dtype=xp.int32),
                xp.empty(decisions, dtype=xp.int32), xp.empty(decisions, dtype=xp.float64), chunk)

    def time_node_occupancy(self):
        """Shared memory per block and blocks per SM of the time-node get_ll kernel of the comp's layout on its device.

        Returns a dict with ``arena_bytes``, the dynamic shared memory of one template, and ``blocks_per_sm``: 0 when a
        block does not fit the device's shared memory, -1 on the CPU. The node sums take 32 bytes per node, spacecraft
        and bin of the node band, so the degree and ``n_side_bins`` set both.
        """
        _, _, arena_bytes, blocks_per_sm = self._time_node_sizes(
            self.stft_comps, self._time_node_layout("time_node_occupancy"))
        return {"arena_bytes": arena_bytes, "blocks_per_sm": blocks_per_sm}

    def _check_time_node_occupancy(self, layout):
        """Refuse a layout whose block does not fit the device and warn at one block per SM; once per layout."""
        key = (layout, self._dffr_settings(None, self.stft_comps)[1], self._TIME_NODE_GUARD_BINS)
        checked = self._time_node_occupancy_checked
        if key in checked:
            return
        _, _, arena_bytes, blocks_per_sm = self._time_node_sizes(self.stft_comps, layout)
        if blocks_per_sm == 0:
            raise ValueError(
                f"the time-node layout needs {arena_bytes} bytes of shared memory per block, more than the device "
                "gives a block: take fewer nodes per panel (degree) or fewer side bins.")
        if blocks_per_sm == 1:
            warnings.warn(
                f"the time-node layout runs one block per SM ({arena_bytes} bytes of shared memory per block); fewer "
                "nodes per panel or fewer side bins would run faster.", RuntimeWarning, stacklevel=3)
        checked[key] = (arena_bytes, blocks_per_sm)

    def _envelope_context(self, linear_envelope, group=None):
        """Per-call `linear_envelope` override, best effort.

        ``stft_comps`` is duck-typed: tests and scripts bind shims carrying only
        ``cpp_fresnel``/``cpp_domain``, and those cannot swap the evaluator.
        ``STFTFresnelWrap`` defaults the flag OFF, so an off request is already
        satisfied there; anything else we cannot honour is warned about rather
        than applied silently.
        """
        target = self.stft_comps if group is None else group
        override = getattr(target, "envelope_override", None)
        if override is not None:
            return override(linear_envelope)
        if linear_envelope is None:
            return nullcontext()
        declared = getattr(target, "linear_envelope", self.linear_envelope)
        if declared is None:
            if not linear_envelope:
                return nullcontext()
        elif bool(declared) == bool(linear_envelope):
            return nullcontext()
        warnings.warn(
            f"linear_envelope={linear_envelope!r} cannot be applied: "
            f"{type(target).__name__} does not support envelope_override, so "
            "the bound evaluator's own setting is used.",
            RuntimeWarning, stacklevel=3)
        return nullcontext()

    def _resolve_indices(self, num_bin, data_index, noise_index):
        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if noise_index is None:
            noise_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            noise_index = self.xp.asarray(noise_index).astype(self.xp.int32)
        return data_index, noise_index

    def _resolve_start_freq_inds(self, start_freq_inds):
        """Per-cell window starts as int32; an empty array means the full grid.

        The kernels read ``start_freq_inds[data_index]``, so this is indexed by CELL, not by
        source, and an empty array reaches C++ as a null pointer.
        """
        if start_freq_inds is None:
            return self.xp.zeros(0, dtype=self.xp.int32)
        return self.xp.ascontiguousarray(
            self.xp.asarray(start_freq_inds), dtype=self.xp.int32
        )

    def get_ll_stft(self, params, data_index=None, noise_index=None,
                    phase_maximize=False, start_freq_inds=None, time_nodes=None):
        """Log-likelihood ``-0.5*(<d|d> + <h|h> - 2<d|h>)`` per binary.

        Also stores the raw complex ``self.d_h_out`` / ``self.h_h_out`` (handy
        for cross-checks against the template-based STFTComputationGroup path).
        ``time_nodes=False`` runs the direct DFFR response for this call; ``None`` keeps the
        comp's time nodes (``time_node_degree``).
        """
        if phase_maximize:
            raise NotImplementedError("Phase maximization not implemented for STFT GB yet.")
        p = self._prep_params(params)
        num_bin = p.shape[0]
        d_h_out = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        h_h_out = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)

        if self.response == "dffr":
            # * One launch per time-node class of the batch: a source's value follows from its own f0.
            for layout, rows in self._time_node_classes(p, time_nodes) or [(None, None)]:
                count = num_bin if rows is None else int(rows.size)
                d_h = d_h_out if rows is None else self.xp.zeros(count, dtype=self.xp.complex128)
                h_h = h_h_out if rows is None else self.xp.zeros(count, dtype=self.xp.complex128)
                self.backend.GBComputationGroupWrap().gb_dffr_get_ll(
                    d_h, h_h,
                    *self._dffr_grid(self.stft_comps),
                    (p if rows is None else p[rows]).flatten(),
                    data_index if rows is None else self.xp.ascontiguousarray(data_index[rows]),
                    noise_index if rows is None else self.xp.ascontiguousarray(noise_index[rows]),
                    count, self.num_params, *self._dffr_settings(None, self.stft_comps),
                    self._resolve_start_freq_inds(start_freq_inds),
                    *self._time_node_arguments(layout, count),
                )
                if rows is not None:
                    d_h_out[rows] = d_h
                    h_h_out[rows] = h_h
        else:
            self.backend.GBComputationGroupWrap().gb_stft_get_ll(
                d_h_out, h_h_out,
                self.cpp_orbits, self.cpp_tdi_config,
                self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
                p.flatten(), data_index, noise_index,
                num_bin, self.num_params, self.T, self.t_ref,
                self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
                self._resolve_start_freq_inds(start_freq_inds),
            )
        self.d_h_out = d_h_out
        self.h_h_out = h_h_out
        d_d_arr = self.stft_comps.d_d
        d_d = d_d_arr[data_index] if d_d_arr is not None else 0.0
        return (-0.5 * (d_d + h_h_out - 2.0 * d_h_out)).real

    def get_swap_ll_stft(self, params_add, params_remove,
                         data_index=None, noise_index=None, start_freq_inds=None):
        """The 5 RJMCMC source-swap inner-product terms per binary.

        On-the-fly STFT analog of :meth:`GBFDComputations.get_swap_ll_fd`.
        Returns ``(like_add, like_remove, d_h_add, d_h_remove, add_add,
        remove_remove, add_remove)``. ``like_add`` / ``like_remove`` are the
        per-binary log-likelihoods of the add / remove template against the
        (shared) data; the five trailing complex arrays are the raw inner
        products an RJMCMC swap combines as
        ``2*Re[(d|h_add) - (d|h_remove)] - [(h_add|h_add) - (h_remove|h_remove)]
        - 2*Re[(h_add|h_remove)]``. They are also stored on ``self`` as
        ``d_h_add`` / ``d_h_remove`` / ``add_add`` / ``remove_remove`` /
        ``add_remove``. With ``params_add == params_remove`` every term collapses
        to the corresponding :meth:`get_ll_stft` ``(d|h)`` / ``(h|h)``.
        """
        pa = self._prep_params(params_add)
        pr = self._prep_params(params_remove)
        num_bin = pa.shape[0]
        assert pr.shape[0] == num_bin

        d_h_a = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        d_h_r = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        aa = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        rr = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        ar = self.xp.zeros(num_bin, dtype=self.xp.complex128)
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)

        if self.response == "dffr":
            self.backend.GBComputationGroupWrap().gb_dffr_swap_ll(
                d_h_a, d_h_r, aa, rr, ar,
                *self._dffr_grid(self.stft_comps),
                pa.flatten(), pr.flatten(),
                data_index, noise_index,
                num_bin, self.num_params, *self._dffr_settings(None, self.stft_comps),
                self._DFFR_ROWS_PER_PASS, self._resolve_start_freq_inds(start_freq_inds),
            )
        else:
            self.backend.GBComputationGroupWrap().gb_stft_swap_ll(
                d_h_a, d_h_r, aa, rr, ar,
                self.cpp_orbits, self.cpp_tdi_config,
                self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
                pa.flatten(), pr.flatten(),
                data_index, noise_index,
                num_bin, self.num_params, self.T, self.t_ref,
                self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
                self._resolve_start_freq_inds(start_freq_inds),
            )
        self.d_h_add, self.d_h_remove = d_h_a, d_h_r
        self.add_add, self.remove_remove, self.add_remove = aa, rr, ar
        d_d_arr = self.stft_comps.d_d
        d_d = d_d_arr[data_index] if d_d_arr is not None else 0.0
        like_add = (-0.5 * (d_d + aa - 2.0 * d_h_a)).real
        like_rem = (-0.5 * (d_d + rr - 2.0 * d_h_r)).real
        return like_add, like_rem, d_h_a, d_h_r, aa, rr, ar

    def get_fstat_ll_stft(self, params, data_index=None, noise_index=None,
                          start_freq_inds=None):
        """F-statistic per binary over the STFT/Fresnel grid.

        Builds the 4 Cornish & Crowder '05 basis filters ``A_i`` at the binary's
        intrinsic ``(f0, fdot, fddot, lam, beta)`` with fixed
        ``(A, iota, psi, phi0) = (2, pi/2, {0, pi/4, 0, pi/4},
        {0, pi, 3*pi/2, pi/2})``.

        Returns
        -------
        N_arr : ndarray, shape ``(num_bin, 4)``
            Per-binary ``Re<d | A_i>``.
        M_mat : ndarray, shape ``(num_bin, 10)``
            Per-binary upper-triangle ``Re<A_i | A_j>`` (i <= j), flattened
            ``[M00, M01, M02, M03, M11, M12, M13, M22, M23, M33]``.

        Compute ``2F = N^T M^{-1} N`` from these via :meth:`fstat_2F`.

        STFT inner products are complex; the F-stat uses the real part (the same
        convention :meth:`get_ll_stft`'s logL uses). The kernel is a thin
        orchestration over the validated Stage-1/2 helpers (``stft_eval_block_ll``
        x4 + ``stft_eval_block_swap`` x6), so ``N`` / ``M`` are byte-identical to
        the matching :meth:`get_ll_stft` (d|A_i),(A_i|A_i) and
        :meth:`get_swap_ll_stft` (A_i|A_j) terms. The raw complex re+im outputs
        are stored on ``self`` as ``N_arr_cmplx`` / ``M_mat_cmplx`` (imag is a
        near-zero diagnostic).
        """
        p = self._prep_params(params)
        num_bin = p.shape[0]
        N_re = self.xp.zeros((num_bin, 4))
        N_im = self.xp.zeros((num_bin, 4))
        M_re = self.xp.zeros((num_bin, 10))
        M_im = self.xp.zeros((num_bin, 10))
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)

        if self.response == "dffr":
            self.backend.GBComputationGroupWrap().gb_dffr_get_fstat_ll(
                N_re.reshape(-1), N_im.reshape(-1),
                M_re.reshape(-1), M_im.reshape(-1),
                *self._dffr_grid(self.stft_comps),
                p.flatten(), data_index, noise_index,
                num_bin, self.num_params, *self._dffr_settings(None, self.stft_comps),
                self._DFFR_ROWS_PER_PASS, self._resolve_start_freq_inds(start_freq_inds),
            )
        else:
            self.backend.GBComputationGroupWrap().gb_stft_get_fstat_ll(
                N_re.reshape(-1), N_im.reshape(-1),
                M_re.reshape(-1), M_im.reshape(-1),
                self.cpp_orbits, self.cpp_tdi_config,
                self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
                p.flatten(), data_index, noise_index,
                num_bin, self.num_params, self.T, self.t_ref,
                self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
                self._resolve_start_freq_inds(start_freq_inds),
            )
        self.N_arr = N_re
        self.M_mat = M_re
        self.N_arr_cmplx = N_re + 1j * N_im
        self.M_mat_cmplx = M_re + 1j * M_im
        return N_re, M_re

    def get_fstat_terms_stft(self, params, data_index=None, noise_index=None,
                             start_freq_inds=None, time_nodes=None):
        """F-statistic per binary from the two templates T+ and Tx; DFFR response only.

        T+ and Tx are the templates at the binary's intrinsic ``(f0, fdot, fddot, lam, beta)``
        with ``(A, iota, phi0) = (2, pi/2, 0)`` and ``psi = 0`` or ``pi/4``. The four basis filters
        of :meth:`get_fstat_ll_stft` are T+, -Tx, i T+ and -i Tx, since phi0 enters a DFFR
        template only as ``exp(-i phi0)``. T+ and Tx share every reception state, so the kernel
        (``dffr_get_fstat`` of LAT's ``lat_dffr_kernels.hh``) evaluates the windowed transforms of
        a pixel once for both and forms (d|T+), (d|Tx), (T+|T+), (Tx|Tx) and (T+|Tx) in one pass.

        Returns
        -------
        N_arr : ndarray, shape ``(num_bin, 4)``
            ``Re(d|A_i)``, the layout of :meth:`get_fstat_ll_stft`.
        M_mat : ndarray, shape ``(num_bin, 10)``
            The upper triangle of ``Re(A_i|A_j)``, the layout of :meth:`get_fstat_ll_stft`, with
            ``M02 = M13 = 0``: the real parts of i times a real norm.
        two_F : ndarray, shape ``(num_bin,)``
            ``2F = N^T M^-1 N`` in closed form from the five products; not finite where T+ and Tx
            are parallel on the support.

        N and M equal those of :meth:`get_fstat_ll_stft` to rounding. ``time_nodes`` as in
        :meth:`get_ll_stft`; with time nodes T+ and Tx share one set of node sums per panel.
        """
        if self.response != "dffr":
            raise NotImplementedError(
                "get_fstat_terms_stft needs response='dffr'; get_fstat_ll_stft serves the "
                "TDI-on-the-fly response.")
        prepared = self._prep_params(params)
        num_bin = prepared.shape[0]
        projections = self.xp.zeros((num_bin, 4))
        overlaps = self.xp.zeros((num_bin, 10))
        two_f = self.xp.zeros(num_bin)
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)

        for layout, rows in self._time_node_classes(prepared, time_nodes) or [(None, None)]:
            count = num_bin if rows is None else int(rows.size)
            class_projections = projections if rows is None else self.xp.zeros((count, 4))
            class_overlaps = overlaps if rows is None else self.xp.zeros((count, 10))
            class_two_f = two_f if rows is None else self.xp.zeros(count)
            self.backend.GBComputationGroupWrap().gb_dffr_get_fstat_terms(
                class_projections.reshape(-1), class_overlaps.reshape(-1), class_two_f,
                *self._dffr_grid(self.stft_comps),
                (prepared if rows is None else prepared[rows]).flatten(),
                data_index if rows is None else self.xp.ascontiguousarray(data_index[rows]),
                noise_index if rows is None else self.xp.ascontiguousarray(noise_index[rows]),
                count, self.num_params, *self._dffr_settings(None, self.stft_comps),
                self._DFFR_ROWS_PER_PASS, self._resolve_start_freq_inds(start_freq_inds),
                *self._time_node_arguments(layout, count),
            )
            if rows is not None:
                projections[rows] = class_projections
                overlaps[rows] = class_overlaps
                two_f[rows] = class_two_f
        self.N_arr, self.M_mat, self.two_F = projections, overlaps, two_f
        return projections, overlaps, two_f

    @staticmethod
    def fstat_2F(N_arr, M_mat):
        """Assemble ``2F = N^T M^{-1} N`` per binary from the F-stat outputs.

        Args:
            N_arr: ``(num_bin, 4)`` real ``<d|A_i>``.
            M_mat: ``(num_bin, 10)`` real upper-triangle ``<A_i|A_j>`` (i <= j,
                row-major) as returned by :meth:`get_fstat_ll_stft`. The flatten
                matches ``numpy.triu_indices(4)`` (= the kernel's ``m_idx``).

        Returns:
            ``(num_bin,)`` numpy array of ``2F`` values. The solve runs in the array module the
            inputs live in (cupy stays on the device, one batched solve for every binary); only the
            result is brought to the host, which callers require -- a study script wraps it in
            ``np.asarray``, and that raises on a cupy array.
        """
        xp = get_array_module(N_arr)
        N_arr = xp.atleast_2d(xp.asarray(N_arr))
        M_mat = xp.atleast_2d(xp.asarray(M_mat))
        rows, cols = np.triu_indices(4)
        M = xp.zeros((N_arr.shape[0], 4, 4), dtype=N_arr.dtype)
        M[:, xp.asarray(rows), xp.asarray(cols)] = M_mat
        # Symmetrise from the upper triangle; halving the diagonal undoes its double count.
        M = M + xp.swapaxes(M, 1, 2)
        diag = xp.arange(4)
        M[:, diag, diag] = M[:, diag, diag] * 0.5
        two_F = xp.einsum("bi,bi->b", N_arr, xp.linalg.solve(M, N_arr[..., None])[..., 0])
        return two_F.get() if hasattr(two_F, "get") else np.asarray(two_F)

    def fill_global_stft(self, params, templates, data_index=None, factors=None,
                         active_band=True, start_freq_inds=None, time_nodes=None):
        """Scatter ``0.5 * factor * fourier_value`` per (time, side-freq, channel)
        pixel into ``templates`` (shape ``(num_templates, nchannels, NT,
        NF_active)`` complex, the layout STFTComputationGroup consumes).
        Accumulates in place (caller pre-zeroes / accumulates). ``time_nodes`` as in
        :meth:`get_ll_stft`."""
        assert isinstance(templates, self.xp.ndarray)
        p = self._prep_params(params)
        num_bin = p.shape[0]
        if data_index is None:
            data_index = self.xp.zeros(num_bin, dtype=self.xp.int32)
        else:
            data_index = self.xp.asarray(data_index).astype(self.xp.int32)
        if factors is None:
            factors = self.xp.ones(num_bin, dtype=self.xp.float64)
        else:
            factors = self.xp.asarray(factors, dtype=self.xp.float64)
        if self.response == "dffr":
            # ? active_band has no DFFR argument: the STFT grid is the active band, and the
            # ? kernels of the default response ignore it too.
            for layout, rows in self._time_node_classes(p, time_nodes) or [(None, None)]:
                count = num_bin if rows is None else int(rows.size)
                self.backend.GBComputationGroupWrap().gb_dffr_fill_global(
                    templates.reshape(-1),
                    *self._dffr_grid(self.stft_comps),
                    (p if rows is None else p[rows]).flatten(),
                    data_index if rows is None else self.xp.ascontiguousarray(data_index[rows]),
                    factors if rows is None else self.xp.ascontiguousarray(factors[rows]),
                    count, self.num_params, *self._dffr_settings(None, self.stft_comps),
                    self._resolve_start_freq_inds(start_freq_inds),
                    *self._time_node_arguments(layout, count),
                )
            return
        self.backend.GBComputationGroupWrap().gb_stft_fill_global(
            templates.reshape(-1),
            self.cpp_orbits, self.cpp_tdi_config,
            self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
            p.flatten(), data_index, factors,
            num_bin, self.num_params, self.T, self.t_ref,
            self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
            active_band,
            self._resolve_start_freq_inds(start_freq_inds),
        )

    def time_node_panels(self, params):
        """What the node stage of the comp's time nodes decides, per binary and panel (diagnostic).

        Returns a dict of arrays of shape ``(num_bin, num_panels)``: ``node_start`` and ``node_width``
        of the node band, ``uses_nodes`` (1 where the pixels in the node band take the time nodes),
        and ``estimate``, the largest leading Chebyshev coefficient of the channels relative to the
        largest channel value at the node segments (-1 where the band was too wide to form it).
        The comp must hold one layout (an integer ``time_node_degree``).
        """
        layout = self._time_node_layout("time_node_panels")
        p = self._prep_params(params)
        num_bin = p.shape[0]
        shape = (num_bin, self._time_node_sizes(self.stft_comps, layout)[0])
        panels = {
            "node_start": self.xp.zeros(shape, dtype=self.xp.int32),
            "node_width": self.xp.zeros(shape, dtype=self.xp.int32),
            "uses_nodes": self.xp.zeros(shape, dtype=self.xp.int32),
            "estimate": self.xp.zeros(shape, dtype=self.xp.float64),
        }
        self.backend.GBComputationGroupWrap().gb_dffr_time_nodes_panels(
            *(array.reshape(-1) for array in panels.values()),
            *self._dffr_grid(self.stft_comps),
            p.flatten(), num_bin, self.num_params, *self._dffr_settings(None, self.stft_comps),
            *self._time_node_numbers(layout),
        )
        return panels

    def time_node_layout(self, num_time_segments, segment_duration):
        """The time-node layout of the comp that the kernels form on a grid of ``num_time_segments`` segments of
        ``segment_duration`` seconds (diagnostic, host arrays).

        Returns a dict: ``panel_first_row`` (``num_panels + 1``, the last the segment count), ``node_rows``
        ``(num_panels, num_nodes)``, ``weights`` ``(num_time_segments, num_nodes)``, the barycentric weights of every
        segment on the nodes of its panel, and ``leading_weights`` ``(num_panels, num_nodes)``, those of the leading
        Chebyshev coefficient. The comp must hold one layout (an integer ``time_node_degree``).
        """
        degree, panel_days = self._time_node_layout("time_node_layout")
        values = int(num_time_segments) * 16
        panel_first_row = np.zeros(int(num_time_segments) + 1, dtype=np.int32)
        node_rows = np.zeros(values, dtype=np.int32)
        weights = np.zeros(values, dtype=np.float64)
        leading_weights = np.zeros(values, dtype=np.float64)
        num_panels, num_nodes = self.backend.GBComputationGroupWrap().gb_dffr_time_nodes_layout(
            panel_first_row, node_rows, weights, leading_weights, int(num_time_segments), float(segment_duration),
            int(degree), float(panel_days))
        return {
            "panel_first_row": panel_first_row[:num_panels + 1],
            "node_rows": node_rows[:num_panels * num_nodes].reshape(num_panels, num_nodes),
            "weights": weights[:int(num_time_segments) * num_nodes].reshape(int(num_time_segments), num_nodes),
            "leading_weights": leading_weights[:num_panels * num_nodes].reshape(num_panels, num_nodes),
        }

    def setup_in_model(self, buffer_aca, params_ref_phys, data_index,
                       N_vals=None) -> None:
        """No-op per-source in-model setup hook (mirrors
        GBFDComputations.setup_in_model; the STFT kernels score directly
        against the residual, no per-source preparation needed)."""
        return None

    def clear_in_model(self) -> None:
        """No-op in-model teardown hook."""
        return None

    _DFFR_GRADIENT_STEP_FACTORS = (3.0, 10.0, 10.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0)

    def _gradient_steps(self, nparams, param_eps, param_scales, param_eps_relative):
        """Finite-difference steps and scales of the gradients: the shared table, widened per
        parameter for DFFR; explicit steps or scales pass through unchanged."""
        eps_theta, scales = self._resolve_eps_and_scales(
            nparams, param_eps, param_scales, param_eps_relative,
        )
        if self.response == "dffr" and param_eps is None and param_scales is None:
            factors = list(self._DFFR_GRADIENT_STEP_FACTORS[:nparams])
            factors += [factors[-1]] * (nparams - len(factors))
            eps_theta = eps_theta * self.xp.asarray(factors, dtype=self.xp.float64)
        return eps_theta, scales

    # ------------------------------------------------------------------
    # Gradients (Stage 3): central finite difference over the 9 params,
    # reusing get_ll_stft / get_swap_ll_stft's exact forward evaluation.
    # Same _resolve_eps_and_scales convention as GBFDComputations (shared
    # via _GBGradEpsMixin): supplying param_scales returns the gradient in
    # rescaled coordinates eta = theta / Delta_theta.
    # ------------------------------------------------------------------
    def get_ll_grad_stft(self, params,
                         param_eps=None,
                         param_scales=None,
                         param_eps_relative=1.0e-6,
                         data_index=None, noise_index=None,
                         linear_envelope=RESPONSE_DEFAULT,
                         start_freq_inds=None):
        """Per-parameter central finite-difference gradient of
        :meth:`get_ll_stft` (logL = Re(d|h) - 0.5*(h|h); the -0.5*(d|d) constant
        cancels in the difference).

        Returns ``grad`` of shape ``(num_bin, nparams)`` holding ``dL/dtheta_k``
        (default) or ``dL/d(eta_k)`` when ``param_scales`` is supplied (see
        :meth:`GBFDComputations.get_ll_grad_fd`). ``param_eps[k] <= 0`` freezes
        parameter ``k``; ``param_eps=None`` takes the shared table, for DFFR with the
        f0 and fdot steps times 10 and the others times 3 (``_gradient_steps``). The
        kernel reuses ``get_ll_stft``'s exact forward evaluation and divides by the
        distance of the two shifted parameter values it used, so it reproduces a
        host-side central difference of ``get_ll_stft`` up to the rounding of
        ``theta_k +- eps_k`` to the nearest double (for f0 = 0.02 Hz the doubles are
        3.5e-18 Hz apart, 8.7e-5 of the shared step of 2e-14 Hz), which a host
        difference carries and the kernel does not.

        ``linear_envelope``: ``True`` or ``False`` forces the envelope on or off, ``None``
        inherits the group's setting. The default, :data:`RESPONSE_DEFAULT`, is ``False`` for
        the TDI-on-the-fly response whatever the bound group carries, because its first-moment
        slope is built from the same TDI stencil and its round-off enters the difference; for
        DFFR it is the group's setting.
        """
        p = self._prep_params(params)
        num_bin = p.shape[0]
        nparams = self.num_params
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)
        eps_theta, scales = self._gradient_steps(
            nparams, param_eps, param_scales, param_eps_relative,
        )
        linear_envelope = self._derivative_envelope(linear_envelope)

        grad_out = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        if self.response == "dffr":
            self.backend.GBComputationGroupWrap().gb_dffr_get_ll_grad(
                grad_out,
                *self._dffr_grid(self.stft_comps),
                p.flatten(), data_index, noise_index,
                eps_theta,
                num_bin, nparams, *self._dffr_settings(linear_envelope, self.stft_comps),
                self._resolve_start_freq_inds(start_freq_inds),
            )
        else:
            with self._envelope_context(linear_envelope):
                self.backend.GBComputationGroupWrap().gb_stft_get_ll_grad(
                    grad_out,
                    self.cpp_orbits, self.cpp_tdi_config,
                    self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
                    p.flatten(), data_index, noise_index,
                    eps_theta,
                    num_bin, nparams, self.T, self.t_ref,
                    self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
                    self._resolve_start_freq_inds(start_freq_inds),
                )
        grad = grad_out.reshape(num_bin, nparams)
        if scales is not None:
            grad = grad * scales[None, :]
        return grad

    def get_swap_ll_grad_stft(self, params_add, params_remove,
                              param_eps_add=None, param_eps_remove=None,
                              param_scales_add=None, param_scales_remove=None,
                              param_eps_relative=1.0e-6,
                              data_index=None, noise_index=None,
                              linear_envelope=RESPONSE_DEFAULT,
                              start_freq_inds=None):
        """Central finite-difference gradients of the swap scalar
        ``S = Re(d|h_add) - Re(d|h_remove) - 0.5*(h_add|h_add)
        - 0.5*(h_remove|h_remove) + Re(h_add|h_remove)`` -- the STFT analog of
        :meth:`GBFDComputations.get_swap_ll_grad_fd` (``S = -0.5*||d - h_add +
        h_remove||^2`` up to the param-independent ``-0.5*(d|d)``).

        Returns ``(grad_add, grad_remove)``, each ``(num_bin, nparams)``:
        ``grad_add`` differentiates ``S`` w.r.t. ``theta_add`` (``theta_remove``
        held fixed); ``grad_remove`` w.r.t. ``theta_remove``. Rescaling
        semantics match :meth:`get_ll_grad_stft`; ``eps_k <= 0`` freezes the
        component. ``linear_envelope`` as in :meth:`get_ll_grad_stft`.
        """
        pa = self._prep_params(params_add)
        pr = self._prep_params(params_remove)
        num_bin = pa.shape[0]
        assert pr.shape[0] == num_bin, (
            f"params_add num_bin {num_bin} != params_remove {pr.shape[0]}"
        )
        nparams = self.num_params
        data_index, noise_index = self._resolve_indices(num_bin, data_index, noise_index)
        eps_theta_add, scales_add = self._gradient_steps(
            nparams, param_eps_add, param_scales_add, param_eps_relative,
        )
        eps_theta_remove, scales_remove = self._gradient_steps(
            nparams, param_eps_remove, param_scales_remove, param_eps_relative,
        )

        grad_add_out    = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        grad_remove_out = self.xp.zeros(num_bin * nparams, dtype=self.xp.float64)
        # Envelope off by default for the TDI-on-the-fly response, as in get_ll_grad_stft:
        # same slope, same round-off, same amplification in a difference.
        linear_envelope = self._derivative_envelope(linear_envelope)
        if self.response == "dffr":
            self.backend.GBComputationGroupWrap().gb_dffr_swap_ll_grad(
                grad_add_out, grad_remove_out,
                *self._dffr_grid(self.stft_comps),
                pa.flatten(), pr.flatten(),
                data_index, noise_index,
                eps_theta_add, eps_theta_remove,
                num_bin, nparams, *self._dffr_settings(linear_envelope, self.stft_comps),
                self._DFFR_ROWS_PER_PASS, self._resolve_start_freq_inds(start_freq_inds),
            )
        else:
            with self._envelope_context(linear_envelope):
                self.backend.GBComputationGroupWrap().gb_stft_swap_ll_grad(
                    grad_add_out, grad_remove_out,
                    self.cpp_orbits, self.cpp_tdi_config,
                    self.stft_comps.cpp_fresnel, self.stft_comps.cpp_domain,
                    pa.flatten(), pr.flatten(),
                    data_index, noise_index,
                    eps_theta_add, eps_theta_remove,
                    num_bin, nparams, self.T, self.t_ref,
                    self.n_side_bins, self.window_factor, self.freq_from_tdi_phase,
                    self._resolve_start_freq_inds(start_freq_inds),
                )
        grad_add = grad_add_out.reshape(num_bin, nparams)
        grad_remove = grad_remove_out.reshape(num_bin, nparams)
        if scales_add is not None:
            grad_add = grad_add * scales_add[None, :]
        if scales_remove is not None:
            grad_remove = grad_remove * scales_remove[None, :]
        return grad_add, grad_remove

    # ------------------------------------------------------------------
    # Fisher information (numerical-first): central differences of the
    # fill_global_stft template rows, contracted with the bound group's
    # inverse covariance under get_ll_stft's own normalization.
    # ------------------------------------------------------------------
    def _resolve_info_group(self, holder):
        """Computation group whose invC rows the Fisher contracts against.

        ``holder`` mirrors the FD/WDM ``information_matrix`` contract (the
        proposal path passes the parent ``AnalysisContainerArray`` so the
        contraction runs against the parent walker rows, whatever band
        buffer the engine currently has this comp bound to). ``None`` keeps
        the bound ``stft_comps``; an ``AnalysisContainerArray`` resolves to
        its (single) split's group; anything else is assumed to already be
        an ``STFTComputationGroup``.
        """
        if holder is None:
            return self.stft_comps
        splits = getattr(holder, "cpp_splits", None)
        if splits is not None:
            if len(splits) != 1:
                raise NotImplementedError(
                    "STFTGBComputations.information_matrix supports a single "
                    f"GPU split (got {len(splits)}); multi-split routing "
                    "arrives with the sharding re-graft."
                )
            return splits[0]
        return holder

    def _information_matrix_steps(self, nparams, param_eps, param_scales,
                                  param_eps_relative):
        """Finite-difference steps and scales shared by the kernel and the reference Fisher."""
        eps_theta, scales = self._resolve_eps_and_scales(
            nparams, param_eps, param_scales, param_eps_relative,
        )
        if param_eps is None and param_scales is None and nparams > 1:
            # Default-table refinement for the astro-track differencing below
            # (measured on the cross-domain fixture): at the shared table's
            # steps, double roundoff in the Fresnel phase leaves Gamma_f0f0
            # ~2% high (f0 step 2e-14 Hz) and Gamma_fdot,fdot ~13% high
            # (fdot step 1e-21). 10x f0 / 100x fdot sit on the converged
            # plateau (<0.4% residual) while still ~1e-9 of a bin width /
            # ~1e-2 of sigma_fdot.
            eps_theta = eps_theta.copy()
            eps_theta[1] = eps_theta[1] * 10.0
            if nparams > 2:
                eps_theta[2] = eps_theta[2] * 100.0
        return eps_theta, scales

    def _information_estimator(self, estimator, easy_central_difference):
        """The Fisher estimator of a call, checked: ``None`` is ``"analytic"`` for DFFR, else ``"stencil"``."""
        if estimator is None:
            estimator = "analytic" if self.response == "dffr" else "stencil"
        if estimator not in ("analytic", "stencil"):
            raise ValueError(f"estimator must be 'analytic', 'stencil' or None, got {estimator!r}.")
        if estimator == "analytic":
            if self.response != "dffr":
                raise ValueError(f"estimator='analytic' needs response='dffr', got {self.response!r}.")
            if easy_central_difference:
                raise ValueError("easy_central_difference applies to estimator='stencil' only.")
        return estimator

    def information_matrix(self, params, holder=None, inds=None,
                           param_eps=None, param_scales=None,
                           param_eps_relative=1.0e-6,
                           easy_central_difference: bool = False,
                           noise_index=None,
                           convert_to_ra_dec: Optional[bool] = None,
                           linear_envelope=RESPONSE_DEFAULT,
                           astro_track: bool = True,
                           start_freq_inds=None,
                           n_side_bins=None,
                           estimator=None,
                           time_nodes=None):
        """Per-source Fisher information matrix over the STFT (Fresnel) domain, from one kernel.

        The kernel builds and contracts the derivative templates per pixel, so there is no
        full-grid workspace and no batch. ``start_freq_inds`` gives the window start of each
        inverse-CSD row, indexed by ``noise_index``; ``None`` is the full grid.

        ``estimator`` picks the derivatives. ``"analytic"`` (``response="dffr"`` only) takes every
        derivative from dual-number tables and the moments M0 to M3 of the midpoint series (LAT's
        ``lat_dffr_analytic_fisher.hh``), on each segment's own band; the steps then only mark
        parameters active, and ``easy_central_difference`` must stay False. ``"stencil"`` is the
        estimator below, kept as the reference of the tests. ``None`` is ``"analytic"`` for
        ``response="dffr"`` and ``"stencil"`` for another response.

        The moments of the analytic estimator come from a series in the chirp rate, 8 terms at
        most, in x = pi |chirp rate| (T / 2)^2 for segments of T seconds. Up to x = 1.2
        (``LAT_MIDPOINT_SERIES_LIMIT`` of LAT's ``lat_fresnel.hh``) the entries hold to about
        1e-6, a rounding-level 1e-12 up to x = 0.2. Beyond x = 1.2 the call raises ValueError:
        2.0e-10 Hz/s on one-day segments, 5.1e-11 Hz/s on two-day segments. The GB prior stays
        below it on one-day segments (x = 1.17 at its lower fdot bound at 30 mHz) and passes it
        on longer ones; a gravitational-wave chirp at 30 mHz gives x = 0.02. For such a source
        only ``"stencil"`` gives a matrix.

        ``time_nodes`` as in :meth:`get_ll_stft`: ``None`` keeps the comp's time nodes, ``False``
        the direct moments. With time nodes the analytic estimator takes the moments of every
        panel from its node segments; the stencil ignores them.

        The stencil has the estimator, steps and arguments of
        :func:`gbgpu.testing.stft_information_matrix_reference`, which is the numerical reference
        the tests check it against. For both estimators ``param_eps[k] <= 0`` freezes parameter
        ``k`` (zero row and column), and the returned matrices are exactly symmetric.
        ``linear_envelope`` as in :meth:`get_ll_grad_stft`. ``n_side_bins`` sets the side bins of
        the derivative templates for this call; ``None`` takes the comp's.

        For ``response="dffr"`` every stencil template equals the ``fill_global_stft`` template of
        its shifted parameters bit for bit. DFFR has one chirp model, so ``astro_track`` does not
        apply to it.

        Returns:
            ``(num_bin, num_derivs, num_derivs)`` real Fisher matrices.
        """
        estimator = self._information_estimator(estimator, easy_central_difference)
        linear_envelope = self._derivative_envelope(linear_envelope)
        if convert_to_ra_dec:
            raise ValueError(
                "STFTGBComputations.information_matrix takes run-frame "
                "params directly; convert_to_ra_dec is not supported."
            )
        xp = self.xp
        group = self._resolve_info_group(holder)

        p = self._prep_params(params)
        num_bin, nparams = p.shape
        if inds is None:
            inds = list(range(nparams))
        else:
            inds = [int(i) for i in xp.asarray(inds).tolist()]
        num_derivs = len(inds)
        # ! The kernel indexes the step table with inds on the device and cannot check the range.
        if any(ind < 0 or ind >= nparams for ind in inds):
            raise ValueError(f"inds {inds} must lie in [0, {nparams}).")

        eps_theta, scales = self._information_matrix_steps(
            nparams, param_eps, param_scales, param_eps_relative,
        )
        side_bins = self.n_side_bins if n_side_bins is None else int(n_side_bins)
        if side_bins < 1:
            raise ValueError(f"n_side_bins must be at least 1, got {side_bins}.")

        info_flat = xp.zeros(num_bin * num_derivs * num_derivs, dtype=xp.float64)
        if num_bin == 0:
            return info_flat.reshape(num_bin, num_derivs, num_derivs)

        _, noise_index = self._resolve_indices(num_bin, None, noise_index)
        assert int(noise_index.max()) < group.num_noise

        # ? Forcing the astro track: the TDI-phase-derived (f0, fdot) carry an evaluation-noise
        # ? floor, so central differences across that machinery diverge as 1/eps. See the note in
        # ? gbgpu.testing.stft_information_matrix_reference.
        freq_from_tdi_phase = False if astro_track else bool(self.freq_from_tdi_phase)
        inds_arr = xp.asarray(inds, dtype=xp.int32)
        eps_arr = xp.ascontiguousarray(xp.asarray(eps_theta, dtype=xp.float64))
        if self.response == "dffr":
            grid = self._dffr_grid(group)
            settings = self._dffr_settings(linear_envelope, group, side_bins)
            window_starts = self._resolve_start_freq_inds(start_freq_inds)
        if estimator == "analytic":
            info_rows = info_flat.reshape(num_bin, num_derivs * num_derivs)
            # * One launch per time-node class of the batch: a source's matrix follows from its own f0.
            for layout, rows in self._time_node_classes(p, time_nodes) or [(None, None)]:
                count = num_bin if rows is None else int(rows.size)
                rows_per_pass = (self._DFFR_ANALYTIC_ROWS_PER_PASS if layout is None
                                 else self._DFFR_ANALYTIC_NODE_ROWS_PER_PASS)
                out = info_flat if rows is None else xp.zeros(count * num_derivs * num_derivs, dtype=xp.float64)
                self.backend.GBComputationGroupWrap().gb_dffr_analytic_information_matrix(
                    out,
                    *grid,
                    (p if rows is None else p[rows]).reshape(-1),
                    noise_index if rows is None else xp.ascontiguousarray(noise_index[rows]),
                    inds_arr, eps_arr,
                    count, nparams, num_derivs, *settings,
                    rows_per_pass,
                    window_starts,
                    self._dffr_analytic_tables(grid, inds_arr, eps_arr, count, nparams, num_derivs, settings,
                                               rows_per_pass),
                    *self._time_node_numbers(layout),
                )
                if rows is not None:
                    info_rows[rows] = out.reshape(count, num_derivs * num_derivs)
        elif self.response == "dffr":
            self.backend.GBComputationGroupWrap().gb_dffr_information_matrix(
                info_flat, *grid, p.reshape(-1), noise_index, inds_arr, eps_arr,
                num_bin, nparams, num_derivs, *settings,
                bool(easy_central_difference), self._DFFR_FISHER_ROWS_PER_PASS, window_starts,
            )
        else:
            with self._envelope_context(linear_envelope, group=group):
                self.backend.GBComputationGroupWrap().gb_stft_information_matrix(
                    info_flat,
                    self.cpp_orbits, self.cpp_tdi_config,
                    group.cpp_fresnel, group.cpp_domain,
                    p.reshape(-1), noise_index, inds_arr, eps_arr,
                    num_bin, nparams, num_derivs, self.T, self.t_ref,
                    side_bins, self.window_factor, freq_from_tdi_phase,
                    bool(easy_central_difference),
                    self._resolve_start_freq_inds(start_freq_inds),
                )

        info = info_flat.reshape(num_bin, num_derivs, num_derivs)
        if scales is not None:
            scales_sel = xp.asarray([scales[i] for i in inds], dtype=xp.float64)
            info = info * scales_sel[None, :, None] * scales_sel[None, None, :]
        return info

from multiprocessing.sharedctypes import Value
import time
import warnings
import abc

import numpy as np

# import constants
from lisatools.utils.constants import *
from .utils.citation import *
from .utils.parallelbase import GBGPUParallelModule

try:
    from lisatools.sensitivity import A1TDISens

    tdi_available = True

except (ModuleNotFoundError, ImportError) as e:
    tdi_available = False
    warnings.warn("tdi module not found. No sensitivity information will be included.")

from .utils.utility import *

from lisatools.detector import EqualArmlengthOrbits, Orbits
from typing import Optional, Sequence, TypeVar, Union

from gpubackendtools.parallelbase import ParallelModuleBase

class GBGPUBase(GBGPUParallelModule, abc.ABC):
    """Generate Galactic Binary Waveforms

    This class generates galactic binary waveforms in the frequency domain,
    in the form of LISA TDI channels X, A, and E. It generates waveforms in batches.
    It can also provide injection signals and calculate likelihoods in batches.
    These batches are run on GPUs or CPUs. When CPUs are used, all available threads
    are leveraged with OpenMP. To adjust the available threads, use ``OMP_NUM_THREADS``
    environmental variable or :func:`gbgpu.utils.set_omp_num_threads`.

    This class can generate waveforms for two different types of GB sources:

        * Circular Galactic binaries
        * Circular Galactic binaries with an eccentric third body (inherited)

    Args:
        force_backend (str, optional): Change to general backend in use. Example options are ``'cpu'`` and ``'gpu'``.
            Default is ``None``. 

    Attributes:
        get_basis_tensors (obj): Cython function.
        GenWave (obj): Cython function.
        GenWaveThird (obj): Cython function.
        unpack_data_1 (obj): Cython function.
        XYZ (obj): Cython function.
        num_bin (int): Number of binaries in the current calculation.
        N_max (int): Maximum points in a waveform based on maximum harmonic mode considered.
        start_inds (list of 1D int xp.ndarray): Start indices into data stream array. q - N/2.
        df (double): Fourier bin spacing.
        X_out, A_out, E_out (1D complex xp.ndarrays): X, A, or E channel TDI templates.
            Each array is a 2D complex array
            of shape (number of points, number of binaries) that is flattened. These can be
            accessed in python with the properties ``X``, ``A``, ``E``.
        N (int): Last N value used.
        d_d (double): <d|d> term in the likelihood.

    """

    def __init__(self, orbits: Orbits = None, force_backend = None):
        GBGPUParallelModule.__init__(self, force_backend=force_backend)
        self.d_d = None
        self._orbit_cache = {}
        self._orbits_t_max = None
        self._zero_index_cache = None
        self.orbits = orbits

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def get_ll_func(self):
        """get_ll c func."""
        return self.backend.get_ll

    @property
    def fill_global_func(self):
        """fill_global c func."""
        return self.backend.fill_global

    @property
    def fastgb_wave_func(self):
        """Fused C++/CUDA FastGB waveform generator (or ``None`` if unavailable)."""
        return getattr(self.backend, "fastgb_wave", None)

    @property
    def orbits(self) -> Orbits:
        """Orbits class."""
        return self._orbits

    @orbits.setter
    def orbits(self, orbits: Orbits) -> None:
        if orbits is None:
            self._orbits = EqualArmlengthOrbits()
        elif not isinstance(orbits, Orbits):
            raise ValueError(
                "Input orbits must be of type Orbits (from LISA Analysis Tools)"
            )
        else:
            self._orbits = orbits
        self.orbits.configure(linear_interp_setup=True)
        self._orbit_cache.clear()
        self._orbits_t_max = float(self._orbits.t_base.max())

    def clear_orbit_cache(self) -> None:
        """Clear cached spacecraft positions and arm unit vectors.

        Call this if ``self.orbits`` is reconfigured or mutated in-place.
        """
        self._orbit_cache.clear()
        self._orbits_t_max = float(self._orbits.t_base.max())

    def _get_cached_orbits(self, T: float, N: int):
        """Return cached time grid, stacked spacecraft positions, and arm vectors."""
        arm_length = float(self.orbits.armlength)
        key = (float(T), int(N), arm_length)
        cached = self._orbit_cache.get(key)
        if cached is not None:
            return cached

        tm = self.xp.linspace(0.0, T, num=N, endpoint=False)
        P1, P2, P3 = self._spacecraft(tm)
        P1 = self.xp.asarray(P1, dtype=self.xp.float64)
        P2 = self.xp.asarray(P2, dtype=self.xp.float64)
        P3 = self.xp.asarray(P3, dtype=self.xp.float64)

        # Contiguous (3, 3 * N) arrays for single-GEMM projections
        P_cat_T = self.xp.ascontiguousarray(self.xp.hstack((P1.T, P2.T, P3.T)))
        inv_arm = 1.0 / arm_length
        r12_T = (P2 - P1).T * inv_arm
        r23_T = (P3 - P2).T * inv_arm
        r31_T = (P1 - P3).T * inv_arm
        r_arms_T = self.xp.ascontiguousarray(self.xp.hstack((r12_T, r23_T, r31_T)))

        if len(self._orbit_cache) >= 16:
            self._orbit_cache.clear()
        cached = (tm, P_cat_T, r_arms_T)
        self._orbit_cache[key] = cached
        return cached

    def _get_zero_index(self, num_bin: int):
        """Return a cached length-``num_bin`` int32 zero array on the active backend."""
        buf = self._zero_index_cache
        if buf is None or buf.shape[0] != num_bin:
            buf = self.xp.zeros(num_bin, dtype=self.xp.int32)
            self._zero_index_cache = buf
        return buf

    @property
    def citation(self):
        """Get citations for this class"""
        return zenodo + cornish_fastb + robson_triple

    def run_wave(
        self,
        amp,
        f0,
        fdot,
        fddot,
        phi0,
        iota,
        psi,
        lam,
        beta,
        *args,
        N=None,
        T=4 * YRSID_SI,
        dt=10.0,
        oversample=1,
        tdi2=False,
    ):
        """Create waveforms in batches.

        This call creates the TDI templates in batches.

        The parameters and code below are based on an implementation of Fast GB
        in the LISA Data Challenges' ``ldc`` package.

        This class can be inherited to build fast waveforms for systems
        with additional astrophysical effects.

        Args:
            amp (double or 1D double np.ndarray): Amplitude parameter.
            f0 (double or 1D double np.ndarray): Initial frequency of gravitational
                wave in Hz.
            fdot (double or 1D double np.ndarray): Initial time derivative of the
                frequency given as Hz/s.
            fddot (double or 1D double np.ndarray): Initial second derivative with
                respect to time of the frequency given in Hz/s^2.
            phi0 (double or 1D double np.ndarray): Initial phase angle of gravitational
                wave given in radians.
            iota (double or 1D double np.ndarray): Inclination of the Galactic binary
                orbit given in radians.
            psi (double or 1D double np.ndarray): Polarization angle of the Galactic
                binary orbit in radians.
            lam (double or 1D double np.ndarray): Ecliptic longitutude of the source
                given in radians.
            beta (double or 1D double np.ndarray): Ecliptic Latitude of the source
                given in radians. This is converted to the spherical polar angle.
            *args (tuple, optional): Flexible parameter to allow for a flexible
                number of argmuments when inherited by other classes.
                If running a circular Galactic binarys, ``args = ()``.
                If ``len(args) != 0``, then the inheriting class must have a
                ``prepare_additional_args`` method.
            N (int, optional): Number of points in waveform.
                This should be determined by the initial frequency, ``f0``. Default is ``None``.
                If ``None``, will use :func:`gbgpu.utils.utility.get_N` function to determine proper ``N``.
            T (double, optional): Observation time in seconds. Default is ``4 * YRSID_SI``.
            dt (double, optional): Observation cadence in seconds. Default is ``10.0`` seconds.
            oversample(int, optional): Oversampling factor compared to the determined ``N``
                value. Final N will be ``oversample * N``. This is only used if N is
                not provided. Default is ``1``.
            tdi2 (bool, optional): If ``True``, produce the TDI channels for TDI 2nd-generation.
                If ``False``, produce TDI 1st-generation. Technically, the current TDI computation
                is not valid for generic LISA orbits, which are dealth with with 2nd-generation TDI,
                only those with an "equal-arm length" condition. Default is ``False``.

            Raises:
                ValueError: Length of ``*args`` is not 0 or 5.

        """

        # get number of observation points and adjust T accordingly
        N_obs = int(T / dt)
        T = N_obs * dt

        if T > self._orbits_t_max:
            raise ValueError(
                f"Observation time ({T}) is larger than length of time in orbital information ({self._orbits_t_max})"
            )

        # if circular base
        if len(args) == 0:
            add_args = ()

        else:
            add_args = self.prepare_additional_args(*args)

        # set N if it is not given based on timescales in the waveform
        if N is None:
            amp_cpu = amp.get() if hasattr(amp, "get") else amp
            f0_cpu = f0.get() if hasattr(f0, "get") else f0
            N_temp = self.special_get_N(
                np.atleast_1d(amp_cpu), np.atleast_1d(f0_cpu), T, *args, oversample=oversample
            )
            N = int(N_temp.max())

        # Bind active array module once to avoid repeated backend-manager lookups
        xp = self.xp

        # ensure 1D float64 arrays on active backend without redundant copies;
        # batch NumPy -> GPU host-to-device copies into a single contiguous (9, num_bin) buffer
        raw_params = (amp, f0, fdot, fddot, phi0, iota, psi, lam, beta)
        stacked_params = None
        if xp is not np and not all(isinstance(p, xp.ndarray) for p in raw_params):
            stacked_cpu = np.vstack(
                [np.atleast_1d(np.asarray(p.get() if hasattr(p, "get") else p, dtype=np.float64)) for p in raw_params]
            )
            stacked_params = xp.asarray(stacked_cpu)
            amp, f0, fdot, fddot, phi0, iota, psi, lam, beta = stacked_params
        else:
            amp, f0, fdot, fddot, phi0, iota, psi, lam, beta = (
                xp.atleast_1d(xp.asarray(p, dtype=xp.float64)) for p in raw_params
            )

        # number of binaries is determined from length of amp array
        self.num_bin = num_bin = len(amp)

        # bin spacing
        self.df = df = 1.0 / T
        self.N = N

        # cached time grid, spacecraft positions, and constellation arm unit vectors
        tm, P_cat_T, r_arms_T = self._get_cached_orbits(T, N)

        # Fused single-kernel C++/CUDA fast path for circular GBs with power-of-2 N <= 1024.
        # Subclasses that override shift_frequency/add_to_argS (e.g. GBGPUThirdBody) or
        # non-power-of-2 / large-N calls fall back to the vectorized Python/CuPy path below.
        fastgb_fn = self.fastgb_wave_func
        if (
            fastgb_fn is not None
            and len(args) == 0
            and type(self).shift_frequency is GBGPU.shift_frequency
            and type(self).add_to_argS is GBGPU.add_to_argS
            and 2 <= N <= 1024
            and (N & (N - 1)) == 0
        ):
            if stacked_params is None:
                stacked_params = xp.vstack((amp, f0, fdot, fddot, phi0, iota, psi, lam, beta))
            XYZf = xp.empty((num_bin, 3, N), dtype=xp.complex128)
            AETf = xp.empty((num_bin, 3, N), dtype=xp.complex128)
            start_inds = xp.empty(num_bin, dtype=xp.int32)
            fastgb_fn(
                XYZf,
                AETf,
                start_inds,
                stacked_params,
                tm,
                P_cat_T,
                r_arms_T,
                float(T),
                float(self.orbits.armlength),
                int(N),
                int(num_bin),
                int(bool(tdi2)),
            )
            self.start_inds = self.kmin = start_inds
            self.XYZf = XYZf
            self.AETf = AETf
            return

        # polar angle from ecliptic latitude
        theta = (0.5 * np.pi) - beta

        cosiota = xp.cos(iota)

        # transfer frequency
        fstar = C_SI / (self.orbits.armlength * 2.0 * np.pi)

        cosps = xp.cos(2.0 * psi)
        sinps = xp.sin(2.0 * psi)

        Aplus = amp * (1.0 + cosiota * cosiota)
        Across = -2.0 * amp * cosiota

        DP = Aplus * cosps - 1.0j * Across * sinps
        DC = -Aplus * sinps - 1.0j * Across * cosps

        # sky location basis vectors packed into (3 * num_bin, 3) for single-GEMM arm projections:
        # [0:B] = k, [B:2B] = u, [2B:3B] = v
        sinth, costh = xp.sin(theta), xp.cos(theta)
        sinph, cosph = xp.sin(lam), xp.cos(lam)
        k_u_v = xp.empty((3 * num_bin, 3), dtype=xp.float64)
        k_u_v[:num_bin, 0] = -sinth * cosph
        k_u_v[:num_bin, 1] = -sinth * sinph
        k_u_v[:num_bin, 2] = -costh
        k_u_v[num_bin : 2 * num_bin, 0] = costh * cosph
        k_u_v[num_bin : 2 * num_bin, 1] = costh * sinph
        k_u_v[num_bin : 2 * num_bin, 2] = -sinth
        k_u_v[2 * num_bin :, 0] = sinph
        k_u_v[2 * num_bin :, 1] = -cosph
        k_u_v[2 * num_bin :, 2] = 0.0

        # time domain information (fully vectorized without (B, 3, N) intermediate tensor loops)
        Gs, q = self._construct_slow_part_fast(
            T,
            P_cat_T,
            r_arms_T,
            tm,
            f0,
            fdot,
            fddot,
            fstar,
            phi0,
            k_u_v,
            DP,
            DC,
            *add_args,
        )

        # transform to TDI observables
        XYZf, f_min = self._computeXYZ(T, Gs, f0, fdot, fddot, fstar, amp, q, tm)

        self.start_inds = self.kmin = xp.round(f_min / df).astype(int)
        fctr = 0.5 * T / N

        # adjust for TDI2 if needed
        if tdi2:
            omegaL = 2.0 * np.pi * f0 * (self.orbits.armlength / C_SI)
            tdi2_factor = 2.0j * xp.sin(2.0 * omegaL) * xp.exp(-2.0j * omegaL)
            XYZf *= (fctr * tdi2_factor)[:, None, None]
        else:
            XYZf *= fctr

        # compute contiguous A, E, T channels directly from X, Y, Z
        X, Y, Z = XYZf[:, 0], XYZf[:, 1], XYZf[:, 2]
        AETf = xp.empty_like(XYZf)
        AETf[:, 0] = (Z - X) * (1.0 / np.sqrt(2.0))
        AETf[:, 1] = (X - 2.0 * Y + Z) * (1.0 / np.sqrt(6.0))
        AETf[:, 2] = (X + Y + Z) * (1.0 / np.sqrt(3.0))
        self.AETf = AETf
        # setup waveforms for efficient GPU likelihood or global template building
        self.XYZf = XYZf

    @property
    def X_out(self):
        """X channel."""
        return self.xp.ascontiguousarray(self.XYZf[:, 0].T).ravel()

    @property
    def Y_out(self):
        """Y channel."""
        return self.xp.ascontiguousarray(self.XYZf[:, 1].T).ravel()

    @property
    def Z_out(self):
        """Z channel."""
        return self.xp.ascontiguousarray(self.XYZf[:, 2].T).ravel()

    @property
    def A_out(self):
        """A channel."""
        return self.xp.ascontiguousarray(self.AETf[:, 0].T).ravel()

    @property
    def E_out(self):
        """E channel."""
        return self.xp.ascontiguousarray(self.AETf[:, 1].T).ravel()

    @property
    def T_out(self):
        """T channel."""
        return self.xp.ascontiguousarray(self.AETf[:, 2].T).ravel()

    def _computeXYZ(self, T, Gs, f0, fdot, fddot, fstar, ampl, q, tm):
        """Compute TDI X, Y, Z from y_sr"""
        xp = self.xp

        # get true frequency as a function of time
        f = (
            f0[:, None]
            + fdot[:, None] * tm[None, :]
            + (0.5 * fddot[:, None]) * (tm[None, :] * tm[None, :])
        )

        # compute transfer function
        omL = f * (1.0 / fstar)
        SomL = xp.sin(omL)
        fctr = xp.exp(-1.0j * omL)
        fctr2 = (4.0 * omL * SomL) * fctr * (1.0 / ampl[:, None])

        # Notes from LDC below

        ### I have factored out 1 - exp(1j*omL) and transformed to
        ### fractional frequency: those are in fctr2
        ### I have removed Ampl to reduce dynamical range, will restore it later

        if isinstance(Gs, tuple):
            # Fast vectorized path: G_fwd = [G12, G23, G31], G_rev = [G21, G32, G13]
            G_fwd, G_rev = Gs
            XYZsl = xp.empty_like(G_fwd)
            XYZsl[:, 0] = fctr2 * (G_rev[:, 0] - G_fwd[:, 2] + (G_fwd[:, 0] - G_rev[:, 2]) * fctr)
            XYZsl[:, 1] = fctr2 * (G_rev[:, 1] - G_fwd[:, 0] + (G_fwd[:, 1] - G_rev[:, 0]) * fctr)
            XYZsl[:, 2] = fctr2 * (G_rev[:, 2] - G_fwd[:, 1] + (G_fwd[:, 2] - G_rev[:, 1]) * fctr)
        else:
            Xsl = Gs["21"] - Gs["31"] + (Gs["12"] - Gs["13"]) * fctr
            Ysl = Gs["32"] - Gs["12"] + (Gs["23"] - Gs["21"]) * fctr
            Zsl = Gs["13"] - Gs["23"] + (Gs["31"] - Gs["32"]) * fctr
            XYZsl = fctr2[:, None, :] * xp.array([Xsl, Ysl, Zsl]).transpose(1, 0, 2)

        # frequency domain slow part
        XYZf = xp.fft.fftshift(xp.fft.fft(XYZsl, axis=-1), axes=-1)
        XYZf *= ampl[:, None, None]

        M = XYZf.shape[2]
        # closest bin frequency
        f_min = (q - 0.5 * M) / T
        return XYZf, f_min

    def _spacecraft(self, t):
        """Compute space craft positions as a function of time"""

        # output arrays
        P1 = self.orbits.get_pos(t, self.xp.full_like(t, 1).astype(self.xp.int32))
        P2 = self.orbits.get_pos(t, self.xp.full_like(t, 2).astype(self.xp.int32))
        P3 = self.orbits.get_pos(t, self.xp.full_like(t, 3).astype(self.xp.int32))
        return [P1, P2, P3]

    def _construct_slow_part_fast(
        self,
        T,
        P_cat_T,
        r_arms_T,
        tm,
        f0,
        fdot,
        fddot,
        fstar,
        phi0,
        k_u_v,
        DP,
        DC,
        *add_args,
    ):
        """Vectorized slow-part construction using cached orbit geometry and direct
        rank-1 polarization contractions ``r^T (v v^T - u u^T) r = (v.r)^2 - (u.r)^2``
        and ``r^T (u v^T + v u^T) r = 2 (u.r)(v.r)``.
        """
        xp = self.xp
        num_bin = len(f0)
        Nt = len(tm)

        # Single BLAS GEMM for wave propagation vector dotted with all 3 spacecraft positions
        k_2d = k_u_v[:num_bin]
        kdotP = (k_2d @ P_cat_T).reshape(num_bin, 3, Nt)
        kdotP /= C_SI

        # Single BLAS GEMM for k, u, v dotted with all 3 arm unit vectors (12, 23, 31)
        kuv_r = (k_u_v @ r_arms_T).reshape(3, num_bin, 3, Nt)
        kdotr_pos = kuv_r[0]
        udotr = kuv_r[1]
        vdotr = kuv_r[2]

        # delayed time at the spacecraft
        xi = tm[None, None, :] - kdotP
        xi2 = xi * xi

        # instantaneous frequency of wave at the spacecraft at xi
        fi = f0[:, None, None] + fdot[:, None, None] * xi + (0.5 * fddot[:, None, None]) * xi2

        # subclass hook (no-op for circular GBGPU; third-body Doppler shift for GBGPUThirdBody)
        fi = self.shift_frequency(fi, xi, *add_args)

        # transfer frequency ratio
        fonfs = fi / fstar

        # index of nearest Fourier bin
        q = xp.rint(f0 * T)
        om = 2.0 * np.pi * f0
        df_rad = 2.0 * np.pi * (q / T)

        # polarization contractions along arms (12, 23, 31)
        A_arms = (
            (vdotr * vdotr - udotr * udotr) * DP[:, None, None]
            + (2.0 * udotr * vdotr) * DC[:, None, None]
        )

        argS = (
            phi0[:, None, None]
            + (om - df_rad)[:, None, None] * tm[None, None, :]
            + (np.pi * fdot[:, None, None]) * xi2
            + ((np.pi / 3.0) * fddot[:, None, None]) * (xi2 * xi)
        )

        # subclass hook (no-op for circular GBGPU; third-body phase for GBGPUThirdBody)
        argS = self.add_to_argS(argS, f0, fdot, fddot, xi, *add_args)

        phase_sc = om[:, None, None] * kdotP - argS

        # Forward links (12, 23, 31) use spacecraft (0, 1, 2) and +k.r
        arg_fwd = 0.5 * fonfs * (1.0 + kdotr_pos)
        G_fwd = (
            0.25
            * (xp.sin(arg_fwd) / arg_fwd)
            * xp.exp(-1.0j * (arg_fwd + phase_sc))
            * A_arms
        )

        # Reverse links (21, 32, 13) use spacecraft (1, 2, 0) and -k.r
        fonfs_rev = xp.empty_like(fonfs)
        fonfs_rev[:, 0] = fonfs[:, 1]
        fonfs_rev[:, 1] = fonfs[:, 2]
        fonfs_rev[:, 2] = fonfs[:, 0]
        phase_rev = xp.empty_like(phase_sc)
        phase_rev[:, 0] = phase_sc[:, 1]
        phase_rev[:, 1] = phase_sc[:, 2]
        phase_rev[:, 2] = phase_sc[:, 0]
        arg_rev = 0.5 * fonfs_rev * (1.0 - kdotr_pos)
        G_rev = (
            0.25
            * (xp.sin(arg_rev) / arg_rev)
            * xp.exp(-1.0j * (arg_rev + phase_rev))
            * A_arms
        )

        return (G_fwd, G_rev), q

    def _construct_slow_part(
        self,
        T,
        arm_length,
        Ps,
        tm,
        f0,
        fdot,
        fddot,
        fstar,
        phi0,
        k,
        DP,
        DC,
        eplus,
        ecross,
        *add_args,
    ):
        """Construct the time-domain function for the slow part of the waveform."""

        # these are the orbits (equal-arm lengths assumed)
        P1, P2, P3 = Ps
        r = dict()

        # unit vectors of constellation arms
        r["12"] = (P2 - P1) / arm_length  ## [3xNt]
        r["13"] = (P3 - P1) / arm_length
        r["23"] = (P3 - P2) / arm_length
        r["31"] = -r["13"]

        # wave propagation axis dotted with constellation unit vectors
        k_2d = k.reshape(-1, 3)
        kdotr = dict()
        for ij in ["12", "13", "23"]:
            kdotr[ij] = self.xp.dot(k_2d, r[ij].T)  ### should be size Nt
            kdotr[ij[-1] + ij[0]] = -kdotr[ij]

        # wave propagation axis dotted with spacecraft positions
        kdotP = self.xp.array(
            [self.xp.dot(k, P1.T), self.xp.dot(k, P2.T), self.xp.dot(k, P3.T)]
        )[:, :, 0].transpose(1, 0, 2)

        kdotP /= C_SI

        Nt = len(tm)

        # delayed time at the spacecraft
        xi = tm - kdotP

        # instantaneous frequency of wave at the spacecraft at xi
        fi = (
            f0[:, None, None]
            + fdot[:, None, None] * xi
            + 1 / 2.0 * fddot[:, None, None] * xi**2
        )

        # for regular GBGPU shift is zero
        fi[:] = self.shift_frequency(fi, xi, *add_args)

        # transfer frequency ratio
        fonfs = fi / fstar  # Ratio of true frequency to transfer frequency

        # LDC notes with '###'
        ### compute transfer f-n
        q = self.xp.rint(f0 * T)  # index of nearest Fourier bin
        df = 2.0 * np.pi * (q / T)
        om = 2.0 * np.pi * f0

        ### The expressions below are arg2_i with om*kR_i factored out
        A = dict()
        for ij in ["12", "23", "31"]:
            aij = (
                self.xp.dot(eplus, r[ij].T) * r[ij].T * DP[:, None, None]
                + self.xp.dot(ecross, r[ij].T) * r[ij].T * DC[:, None, None]
            )
            A[ij] = aij.sum(axis=1)

        # below is information from the LDC about matching the original LDC.
        # The current code matches the time-domain-generated tempaltes in the LDC.

        # These are wfm->TR + 1j*TI in c-code

        # arg2_1 = 2.0*np.pi*f0*xi[0] + phi0 - df*tm + np.pi*fdot*(xi[0]**2)
        # arg2_2 = 2.0*np.pi*f0*xi[1] + phi0 - df*tm + np.pi*fdot*(xi[1]**2)
        # arg2_3 = 2.0*np.pi*f0*xi[2] + phi0 - df*tm + np.pi*fdot*(xi[2]**2)

        ### These (y_sr) reproduce exactly the FastGB results
        # self.y12 = 0.25*np.sin(arg12)/arg12 * np.exp(1.j*(arg12 + arg2_1)) * ( Dp12*self.DP + Dc12*self.DC )
        # self.y23 = 0.25*np.sin(arg23)/arg23 * np.exp(1.j*(arg23 + arg2_2)) * ( Dp23*self.DP + Dc23*self.DC )
        # self.y31 = 0.25*np.sin(arg31)/arg31 * np.exp(1.j*(arg31 + arg2_3)) * ( Dp31*self.DP + Dc31*self.DC )
        # self.y21 = 0.25*np.sin(arg21)/arg21 * np.exp(1.j*(arg21 + arg2_2)) * ( Dp12*self.DP + Dc12*self.DC )
        # self.y32 = 0.25*np.sin(arg32)/arg32 * np.exp(1.j*(arg32 + arg2_3)) * ( Dp23*self.DP + Dc23*self.DC )
        # self.y13 = 0.25*np.sin(arg13)/arg13 * np.exp(1.j*(arg13 + arg2_1)) * ( Dp31*self.DP + Dc31*self.DC )

        ### Those are corrected values which match the time domain results.
        ## om*kdotP_i singed out for comparison with another code.

        argS = (
            phi0[:, None, None]
            + (om[:, None, None] - df[:, None, None]) * tm[None, None, :]
            + np.pi * fdot[:, None, None] * (xi**2)
            + 1 / 3 * np.pi * fddot[:, None, None] * (xi**3)
        )

        # regular GBGPU does not add anything
        argS[:] = self.add_to_argS(argS, f0, fdot, fddot, xi, *add_args)

        kdotP = om[:, None, None] * kdotP - argS

        # get Gs transfer functions
        Gs = dict()
        for ij, ij_sym, s in [
            ("12", "12", 0),
            ("23", "23", 1),
            ("31", "31", 2),
            ("21", "12", 1),
            ("32", "23", 2),
            ("13", "31", 0),
        ]:

            arg_ij = 0.5 * fonfs[:, s, :] * (1 + kdotr[ij])
            Gs[ij] = (
                0.25
                * self.xp.sin(arg_ij)
                / arg_ij
                * self.xp.exp(-1.0j * (arg_ij + kdotP[:, s]))
                * A[ij_sym]
            )
        ### Lines blow are extractions from another python code and from C-code in LDC
        # y = -0.5j*self.omL*A*sinc(args)*np.exp(-1.0j*(args + self.om*kq))
        # args = 0.5*self.omL*(1.0 - kn)
        # arg12 = 0.5*fonfs[0,:] * (1 + kdotr12)
        # arg2_1 = 2.0*np.pi*f0*xi[0] + phi0 - df*tm + np.pi*self.fdot*(xi[0]**2)  -> om*k.Ri
        # arg1 = 0.5*wfm->fonfs[i]*(1. + wfm->kdotr[i][j])
        # arg2 =  PI*2*f0*wfm->xi[i] + phi0 - df*t
        # sinc = 0.25*sin(arg1)/arg1
        # tran1r = aevol*(wfm->dplus[i][j]*wfm->DPr + wfm->dcross[i][j]*wfm->DCr)
        # tran1i = aevol*(wfm->dplus[i][j]*wfm->DPi + wfm->dcross[i][j]*wfm->DCi)
        # tran2r = cos(arg1 + arg2)
        # tran2i = sin(arg1 + arg2)
        # wfm->TR[i][j] = sinc*(tran1r*tran2r - tran1i*tran2i)
        # wfm->TI[i][j] = sinc*(tran1r*tran2i + tran1i*tran2r)
        return Gs, q

    @property
    def A(self):
        """return A channel reshaped based on number of binaries"""
        return self.AETf[:, 0]

    @property
    def E(self):
        """return E channel reshaped based on number of binaries"""
        return self.AETf[:, 1]

    @property
    def T(self):
        """return T channel reshaped based on number of binaries"""
        return self.AETf[:, 2]

    @property
    def X(self):
        """return X channel reshaped based on number of binaries"""
        return self.XYZf[:, 0]

    @property
    def Y(self):
        """return Y channel reshaped based on number of binaries"""
        return self.XYZf[:, 1]

    @property
    def Z(self):
        """return Z channel reshaped based on number of binaries"""
        return self.XYZf[:, 2]

    @property
    def freqs(self):
        """Return frequencies associated with each signal"""
        freqs_out = (
            self.xp.arange(self.N)[None, :] + self.start_inds[:, None]
        ) * self.df
        return freqs_out

    def get_ll(
        self,
        params,
        data,
        psd,
        phase_marginalize=False,
        start_freq_ind=0,
        data_index=None,
        noise_index=None,
        return_gpu=False,
        **kwargs,
    ):
        """Get batched log likelihood

        Generate the individual log likelihood for a batched set of Galactic binaries.
        This is also GPU/CPU agnostic.

        Args:
            params (2D double np.ndarrays): Parameters of all binaries to be calculated.
                The shape is ``(number of parameters, number of binaries)``.
            data (length 2 list of 1D or 2D complex128 xp.ndarrays): List of arrays representing the data
                stream. These should be CuPy arrays if running on the GPU, NumPy
                arrays if running on a CPU. The list should be [A channel, E channel].
                Should be 1D if only one data stream is analyzed. If 2D, shape is
                ``(number of data streams, data_length)``. If 2D,
                user must also provide ``data_index`` kwarg.
            psd (length 2 list of 1D or 2D double xp.ndarrays): List of arrays representing
                the power spectral density (PSD) in the noise.
                These should be CuPy arrays if running on the GPU, NumPy
                arrays if running on a CPU. The list should be [A channel, E channel].
                Should be 1D if only one PSD is analyzed. If 2D, shape is
                ``(number of PSDs, data_length)``. If 2D,
                user must also provide ``noise_index`` kwarg.
            phase_marginalize (bool, optional): If True, marginalize over the initial phase.
                Default is False.
            start_freq_ind (int, optional): Starting index into the frequency-domain data stream
                for the first entry of ``data``/``psd``. This is used if a subset of a full data stream
                is presented for the computation. If providing mutliple data streams in ``data``, this single
                start index value will apply to all of them.
            data_index (1D xp.int32 array, optional): If providing 2D ``data``, need to provide ``data_index``
                to indicate the data stream associated with each waveform for which the log-Likelihood
                is being computed. For example, if you have 100 binaries with 5 different data streams,
                ``data_index`` will be a length-100 xp.int32 array with values 0 to 4, indicating the specific
                data stream to use for each source.
                If ``None``, this will be filled with zeros and only analyzed with the first
                data stream given. Default is ``None``.
            noise_index (1D xp.int32 array, optional): If providing 2D ``psd``, need to provide ``noise_index``
                to indicate the PSD associated with each waveform for which the log-Likelihood
                is being computed. For example, if you have 100 binaries with 5 different PSDs,
                ``noise_index`` will be a length-100 xp.int32 array with values 0 to 4, indicating the specific
                PSD to use for each source.
                If ``None``, this will be filled with zeros and only analyzed with the first
                PSD given. Default is ``None``.
            return_gpu (bool, optional): If ``True`` and running on a GPU backend, return
                the log-likelihood array on the GPU without transferring to host memory.
                Default is ``False``.
            **kwargs (dict, optional): Passes keyword arguments to the :func:`run_wave` method.

        Raises:
            TypeError: If data arrays are NumPy/CuPy while template arrays are CuPy/NumPy.

        Returns:
            1D double np.ndarray or xp.ndarray: Log likelihood values associated with each binary.

        """

        if self.d_d is None:
            raise ValueError(
                "self.d_d attribute must be set before computing log-Likelihood. This attribute is the data with data inner product (<d|d>)."
            )

        # produce TDI templates
        self.run_wave(*params, **kwargs)

        xp = self.xp
        df = self.df

        # check if arrays are of same type
        if isinstance(data[0], xp.ndarray) is False:
            raise TypeError(
                "Make sure the data arrays are the same type as template arrays (cupy vs numpy)."
            )

        # make sure index information is provided properly (zero-copy when already base-aligned C-contiguous)
        def _as_flat_base_aligned(arr):
            if hasattr(arr, "data") and getattr(arr.data, "offset", 0) != 0:
                return arr.copy().ravel()
            return xp.ascontiguousarray(arr).ravel()

        if data[0].ndim == 1:
            if data_index is not None:
                raise ValueError("If inputing 1D data, cannot use data_index kwarg.")
            if noise_index is not None:
                raise ValueError("If inputing 1D data, cannot use noise_index kwarg.")

            data_length = data[0].shape[0]

        elif data[0].ndim == 2:
            data_length = data[0].shape[1]
            data = [_as_flat_base_aligned(dat) for dat in data]

        if psd[0].ndim == 2:
            psd = [_as_flat_base_aligned(psd_i) for psd_i in psd]

        # fill index values if not given (reuse zero buffer and avoid GPU->CPU .max() sync)
        user_data_index = data_index is not None
        user_noise_index = noise_index is not None
        if not user_data_index:
            data_index = self._get_zero_index(self.num_bin)
        if not user_noise_index:
            noise_index = self._get_zero_index(self.num_bin)

        # check that index values are ready for computation
        assert len(data_index) == self.num_bin
        assert len(data_index) == len(noise_index)
        assert data_index.dtype == xp.int32
        assert noise_index.dtype == xp.int32
        if user_data_index:
            assert int(data_index.max()) * data_length <= len(data[0])
        if user_noise_index:
            assert int(noise_index.max()) * data_length <= len(psd[0])

        # initialize Likelihood terms <d|h> and <h|h> (kernel writes every entry 0..num_bin-1)
        d_h = xp.empty(self.num_bin, dtype=xp.complex128)
        h_h = xp.empty(self.num_bin, dtype=xp.complex128)

        # shift start inds based on the starting index of the data stream
        start_inds_temp = (self.start_inds - start_freq_ind).astype(xp.int32)

        # get ll through C/CUDA
        self.get_ll_func(
            d_h,
            h_h,
            self.A_out,
            self.E_out,
            data[0],
            data[1],
            psd[0],
            psd[1],
            df,
            start_inds_temp,
            self.N,
            self.num_bin,
            data_index,
            noise_index,
            data_length,
        )

        if phase_marginalize:
            self.non_marg_d_h = d_h.copy()
            if not return_gpu and hasattr(self.non_marg_d_h, "get"):
                self.non_marg_d_h = self.non_marg_d_h.get()

            d_h = xp.abs(d_h)

        # store these likelihood terms for later if needed
        self.h_h = h_h
        self.d_h = d_h

        # compute Likelihood
        like_out = -0.5 * (self.d_d + h_h.real - 2.0 * d_h.real)

        # back to CPU if on GPU unless return_gpu=True
        if not return_gpu and hasattr(like_out, "get"):
            return like_out.get()
        return like_out

    def fill_global_template(
        self, group_index, templates, A, E, start_inds, N=None, start_freq_ind=0
    ):
        """Fill many global templates with waveforms

        This method takes already generated waveforms (``A, E, start_inds``)
        and their associated grouping index (``group_index``) and fills
        buffer tempalte arrays (``templates``).

        This method combines waveforms that have already been created.
        When a user does not have the waveforms in hand, they should
        use the :func:`generate_global_template` method.

        Args:
            group_index (1D double int32 xp.ndarray): Index indicating to which template each individual binary belongs.
            templates (3D complex128 xp.ndarray): Buffer array for template output to filled in place.
                The shape is ``(number of templates, 2, data_length)``. The ``2`` is
                for the ``A`` and ``E`` TDI channels in that order.
            A (1D or 2D complex128 xp.ndarray): TDI A channel template values for each individual binary.
                The shape if 2D is ``(number of binaries, N)''. In 1D, the array should be arranged so that
                it resembles ``(number of binaries, N).transpose().flatten()``.
                After running waveforms, this is how ``self.A_out`` is arranged.
            E (1D 2D complex128 xp.ndarray): TDI E channel template values for each individual binary.
                The shape if 2D is ``(number of binaries, N)''. In 1D, the array should be arranged so that
                it resembles ``(number of binaries, N).transpose().flatten()``.
                After running waveforms, this is how ``self.E_out`` is arranged.
            start_inds (1D int32 xp.ndarray): The start indices of each binary waveform
                in the full Fourier transform: ``int(f0/T) - N/2``.
            N (int, optional): The length of the A and E channels for each individual binary.
                When ``A`` and ``E`` are 1D, ``N`` must be given. Default is ``None``.
            start_freq_ind (int, optional): Starting index into the frequency-domain data stream
                for the first entry of ``templates``. This is used if a subset of a full data stream
                is presented for the computation.

        Raises:
            TypeError: If data arrays are NumPy/CuPy while tempalte arrays are CuPy/NumPy.
            ValueError: Inputs are not correctly provided.

        """

        # get shape of information
        total_groups, nchannels, data_length = templates.shape
        group_index = self.xp.asarray(group_index, dtype=self.xp.int32)
        num_bin = len(group_index)

        if nchannels < 2:
            raise ValueError("Calculates for A and E channels.")
        elif nchannels > 2:
            warnings.warn("Only calculating A and E channels here currently.")

        # check if arrays are of same type
        if isinstance(templates, self.xp.ndarray) is False:
            raise TypeError(
                "Make sure the data arrays are the same type as template arrays (cupy vs numpy)."
            )

        # prepare temporary buffers for C/CUDA
        # These are required to ensure the python memory order
        # is read properly in C/CUDA
        template_A = self.xp.zeros_like(
            templates[:, 0], dtype=self.xp.complex128
        ).flatten()
        template_E = self.xp.zeros_like(
            templates[:, 1], dtype=self.xp.complex128
        ).flatten()

        # shift start inds (see above)
        start_inds = (start_inds - start_freq_ind).astype(self.xp.int32)

        # check A, E, N inputs
        if A.ndim > 2 or E.ndim > 2:
            raise ValueError("A_in, E_in have maximum allowable dimension of 2.")
        elif A.ndim == 2:
            N = A.shape[1]
            assert E.ndim == 2
            # assumes the shape is the same as self.A
            A = A.T.flatten()
            E = E.T.flatten()

        elif A.ndim == 1:
            if N is None:
                raise ValueError(
                    "If providing a 1D flattened array for A and E, the N kwarg also needs to be provided."
                )

        # fill the templates in C/CUDA
        self.fill_global_func(
            template_A,
            template_E,
            A,
            E,
            start_inds,
            N,
            num_bin,
            group_index,
            data_length,
        )

        # read out to buffer arrays
        templates[:, 0] = template_A.reshape(total_groups, data_length)
        templates[:, 1] = template_E.reshape(total_groups, data_length)

    def generate_global_template(
        self,
        params,
        group_index,
        templates,
        start_freq_ind=0,
        **kwargs,
    ):
        """Generate global templates from binary parameters

        Generate waveforms in batches and then combine them into
        global fit templates. This method wraps :func:`fill_global_template`
        by building the waveforms first.

        Args:
            params (2D double np.ndarrays): Parameters of all binaries to be calculated.
                The shape is ``(number of parameters, number of binaries)``.
            group_index (1D double int32 xp.ndarray): Index indicating to which template each individual binary belongs.
            templates (3D complex128 xp.ndarray): Buffer array for template output to filled in place.
                The shape is ``(number of templates, 2, data_length)``. The ``2`` is
                for the ``A`` and ``E`` TDI channels in that order.
            start_freq_ind (int, optional): Starting index into the frequency-domain data stream
                for the first entry of ``templates``. This is used if a subset of a full data stream
                is presented for the computation.
            **kwargs (dict, optional): Passes keyword arguments to :func:`run_wave` function above.

        """

        # produce TDI templates
        self.run_wave(*params.T, **kwargs)
        self.fill_global_template(
            group_index,
            templates,
            self.A_out,
            self.E_out,
            self.start_inds,
            self.N,
            start_freq_ind=start_freq_ind,
        )
        return

    def inject_signal(self, *args, fmax=None, T=4.0 * YRSID_SI, dt=10.0, **kwargs):
        """Inject a single signal

        Provides the injection of a single signal into a data stream with frequencies
        spanning from 0.0 to fmax with 1/T spacing (from Fourier transform).

        Args:
            *args (list, tuple, or 1D double np.array): Arguments to provide to
                :func:`run_wave` to build the TDI templates for injection.
            fmax (double, optional): Maximum frequency to use in data stream.
                If ``None``, will use ``1/(2 * dt)``.
                Default is ``None``.
            T (double, optional): Observation time in seconds. Default is ``4 * YRSID_SI``.
            dt (double, optional): Observation cadence in seconds. Default is ``10.0`` seconds.
            **kwargs (dict, optional): Passes kwargs to :func:`run_wave`.

        Returns:
            Tuple of 1D np.ndarrays: NumPy arrays for the A channel and
                E channel: ``(A channel, E channel)``. Need to convert to CuPy if working
                on GPU.

        """

        # get binspacing
        if fmax is None:
            fmax = 1 / (2 * dt)

        if T > self._orbits_t_max:
            raise ValueError(
                f"Observation time ({T}) is larger than length of time in orbital information ({self._orbits_t_max})"
            )

        # adjust inputs for run wave
        N_obs = int(T / dt)
        T = N_obs * dt
        kwargs["T"] = T
        kwargs["dt"] = dt
        self.df = df = 1 / T

        # create frequencies
        f = np.arange(0.0, fmax + df, df)
        num = len(f)

        # NumPy arrays for data streams of injections
        A_out = np.zeros(num, dtype=np.complex128)
        E_out = np.zeros(num, dtype=np.complex128)

        # build the templates
        self.run_wave(*args, **kwargs)

        # add each mode to the templates
        start = self.start_inds[0]

        # if using GPU, will return to CPU
        if self.backend.uses_gpu:
            A_temp = self.A_out.squeeze().get()
            E_temp = self.E_out.squeeze().get()

        else:
            A_temp = self.A_out.squeeze()
            E_temp = self.E_out.squeeze()

        # fill the data streams at the4 proper frqeuencies
        A_out[start.item() : start.item() + self.N] = A_temp
        E_out[start.item() : start.item() + self.N] = E_temp

        return A_out, E_out

    def _apply_parameter_transforms(self, params, parameter_transforms):
        """Apply parameter transformations to params for Information Matrix."""
        for ind_trans, trans in parameter_transforms.items():
            if isinstance(ind_trans, int):
                params[ind_trans] = trans(params[ind_trans])
            else:
                params[np.asarray(ind_trans)] = trans(*params[np.asarray(ind_trans)])
        return params

    def information_matrix(
        self,
        params,
        eps=1e-9,
        parameter_transforms={},
        inds=None,
        N=1024,
        psd_func=None,
        psd_kwargs={},
        easy_central_difference=False,
        return_gpu=False,
        **kwargs,
    ):
        """Get the information matrix for a batch.

        This function computes the Information matrix for a batch of Galactic binaries.
        It uses a 2nd order calculation for the derivative if ``easy_central_difference`` is ``False``:

        ..math:: \\frac{dh}{d\\lambda_i} = \\frac{-h(\\lambda_i + 2\\epsilon) + h(\\lambda_i - 2\\epsilon) + 8(h(\\lambda_i + \\epsilon) - h(\\lambda_i - \\epsilon))}{12\\epsilson}

        Otherwise, it will just calculate the derivate with a first-order central difference.

        This function maps all parameter values to 1. For example, if the square root of
        the diagonal of the associated covariance matrix is 1e-7 for the frequency
        parameter, then the standard deviation in the frequency is ``1e-7 * f0``. To
        properly use with covariance values not on the diagonal, they will have to be
        multipled by the parameters: :math:`C_{ij} \\vec{\\theta}_j`.

        Args:
            params (2D double np.ndarrays): Parameters of all binaries to be calculated.
                The shape is ``(number of parameters, number of binaries)``.
                See :func:`run_wave` for more information on the adjustable
                number of parameters when calculating for a third body.
            eps (double, optional): Step to take when calculating the derivative.
                The step is relative difference. Default is ``1e-9``.
            parameter_transforms (dict, optional): Dictionary containing the parameter transform
                functions. The keys in the dict should be the index associated with the parameter.
                The items should be the actual transform function. Default is no transforms (``{}``).
            inds (1D int np.ndarray, optional): Numpy array with the indexes of the parameters to
                test in the Information matrix. Default is ``None``. When it is not given, it defaults to
                all parameters.
            N (int, optional): Number of points for the waveform. Same as the ``N`` parameter in
                :func:`run_wave`. We recommend using higher ``N`` in the Information Matrix
                computation because of the numerical derivatives. Default is ``1024``.
            psd_func (object, optional): Function to compute the PSD for the A and E channels.
                Must take on argument: the frequencies as an xp.ndarray. When ``None``,
                it attemps to use the sensitivity functions from LISA Analysis Tools.
            psd_kwargs (dict, optional): Keyword arguments for the TDI noise generator. Default is ``None``.
            easy_central_difference (bool, optional): If ``True``, compute the derivatives with
                a first-order central difference computation. If ``False``, use the higher order
                derivative that computes two more waveforms during the derivative calculation.
                Default is ``False``.
            return_gpu (False, optional): If ``True`` and backend is GPU-based, return Information
                matrices in cupy array. Default is ``False``.

        Returns:
            3D xp.ndarray: Information Matrices for all binaries with shape: ``(number of binaries, number of parameters, number of parameters)``.

        Raises:
            ValueError: Step size issues.
            ModuleNotFoundError: LISA Analysis Tools package not available.
                Occurs when NOT providing ``psd_func`` kwarg.

        """

        if psd_func is None:
            # check if sensitivity information is available
            if not tdi_available:
                raise ModuleNotFoundError(
                    "Sensitivity curve information through LISA Analysis Tools is not available. Stock option for Information matrix will not work. Please install LISA Analysis Tools (pip install lisaanalysistools)."
                )
            psd_func = A1TDISens.get_Sn

        if N is None:
            raise ValueError("N must be provided up front for Infromation Matrix.")
        # put the N used here into kwargs
        kwargs["N"] = N

        params = np.atleast_2d(params)

        # get shape information
        num_params = len(params)
        num_bins = len(params[0])

        # fill inds if not given
        if inds is None:
            inds = np.arange(num_params)

        # setup holder arrays
        num_derivs = len(inds)
        info_matrix = self.xp.zeros((num_bins, num_derivs, num_derivs))

        # derivative buffer for waveforms
        dh = self.xp.zeros((num_bins, num_derivs, 2, N), self.xp.complex128)

        for i, ind in enumerate(inds):
            # 1 eps up derivative
            # map all the parameters to 1
            params_up_1 = np.ones_like(params)
            params_up_1[ind] += 1 * eps
            params_up_1 *= params
            params_up_1 = self._apply_parameter_transforms(
                params_up_1, parameter_transforms
            )
            self.run_wave(*params_up_1, **kwargs)
            h_I_up_eps = self.AETf[:, :2].copy()

            # 1 eps down derivative
            # map all the parameters to 1
            params_down_1 = np.ones_like(params)
            params_down_1[ind] -= 1 * eps
            params_down_1 *= params
            params_down_1 = self._apply_parameter_transforms(
                params_down_1, parameter_transforms
            )
            self.run_wave(*params_down_1, **kwargs)
            h_I_down_eps = self.AETf[:, :2].copy()

            # compute derivative and store
            if easy_central_difference:
                dh[:, i] = (h_I_up_eps - h_I_down_eps) / (2 * eps)

            else:
                # higher degree derivative computation

                # 2 eps up derivative
                # map all the parameters to 1
                params_up_2 = np.ones_like(params)
                params_up_2[ind] += 2 * eps
                params_up_2 *= params
                params_up_2 = self._apply_parameter_transforms(
                    params_up_2, parameter_transforms
                )
                self.run_wave(*params_up_2, **kwargs)
                h_I_up_2eps = self.AETf[:, :2].copy()
                if not np.all(self.start_inds == self.start_inds[0]):
                    raise ValueError(
                        "The user should decrease steps size (eps) because the frequency bins are changing during derivative calculation, which is not allowed."
                    )

                # 2 eps down derivative
                # map all the parameters to 1
                params_down_2 = np.ones_like(params)
                params_down_2[ind] -= 2 * eps
                params_down_2 *= params
                params_down_2 = self._apply_parameter_transforms(
                    params_down_2, parameter_transforms
                )
                self.run_wave(*params_down_2, **kwargs)
                h_I_down_2eps = self.AETf[:, :2]

                dh[:, i] = (
                    -h_I_up_2eps + h_I_down_2eps + 8 * (h_I_up_eps - h_I_down_eps)
                ) / (12 * eps)

        # get frequencies for each binary
        freqs = self.freqs

        # get psd
        psd = self.xp.asarray(psd_func(freqs, **psd_kwargs))

        # compute Information matrix via inner products
        for i in range(num_derivs):
            for j in range(i, num_derivs):
                # innter product between derivatives
                inner_prod = (
                    4
                    * self.df
                    * self.xp.sum(
                        (dh[:, i].conj() * dh[:, j]).real / psd[:, None, :], axis=(1, 2)
                    )
                )

                # symmetry
                info_matrix[:, i, j] = inner_prod
                info_matrix[:, j, i] = info_matrix[:, i, j]

        # copy to cpu if needed
        if self.backend.uses_gpu and return_gpu is False:
            info_matrix = info_matrix.get()

        return info_matrix
    
    @abc.abstractmethod
    def add_to_argS(self, argS, f0, fdot, fddot, xi, *args):
        """Update ``argS`` in FastGB formalism for third-body effect

        ``argS`` is an effective phase that goes into ``kdotP`` in the construction
        of the slow part of the waveform. ``kdotP`` is then included directly
        in the transfer function. See :meth:`gbgpu.gbgpu.GBGPU._construct_slow_part`
        for the use of argS in the larger code.

        Args:
            argS (3D double xp.ndarray): Special phase evaluation that goes into ``kdotP``.
                Shape is ``(num binaries, 3 spacecraft, N)``.
            f0 (1D double np.ndarray): Initial frequency of gravitational
                wave in Hz.
            fdot (1D double np.ndarray): Initial time derivative of the
                frequency given as Hz/s.
            fddot (1D double np.ndarray): Initial second derivative with
                respect to time of the frequency given in Hz/s^2.
            xi (3D double xp.ndarray): Time at each spacecraft.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            T (double): Observation time in seconds.
            *args (tuple): Args returned from :meth:`prepare_additional_args`.

        Returns:
            3D double xp.ndarray: Updated ``argS`` with third-body effect

        """
        raise NotImplementedError
    
    @abc.abstractmethod
    def prepare_additional_args(self, *args):
        """Prepare the arguments special to this class

        This function must take in the extra ``args`` input
        into :meth:`GBGPU.run_wave` and transform them as needed
        to input into the rest of the code. If using GPUs,
        this is where the parameters are copied to GPUs.

        Args:
            *args (tuple): Any additional args to be dealt with.

        Returns:
            Tuple: New args. In the rest of the code this is ``add_args``.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def special_get_N(
        self,
        amp,
        f0,
        T,
        *args,
        oversample=1,
    ):
        """Determine proper sampling rate in time domain for slow-part.

        Args:
            amp (double or 1D double np.ndarray): Amplitude parameter.
            f0 (double or 1D double np.ndarray): Initial frequency of gravitational
                wave in Hz.
            T (double): Observation time in seconds.
            *args (tuple): Args input for beyond-GBGPU functionality.
            oversample(int, optional): Oversampling factor compared to the determined ``N``
                value. Final N will be ``oversample * N``. This is only used if N is
                not provided. Default is ``1``.
        Returns:
            1D int32 xp.ndarray: Number of time-domain points recommended for each binary.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def shift_frequency(self, fi, xi, *args):
        """Shift the evolution of the frequency in the slow part

        Args:
            fi (3D double xp.ndarray): Instantaneous frequencies of the
                wave before applying third-body effect at each spacecraft as a function of time.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            xi (3D double xp.ndarray): Time at each spacecraft.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            *args (tuple): Args returned from :meth:`prepare_additional_args`.

        Returns:
            3D double xp.ndarray: Updated frequencies with third-body effect.

        """
        raise NotImplementedError



class GBGPU(GBGPUBase):
    """Inherit this class to expand on GBGPU waveforms.

    The required methods to be added are shown below.

    """

    def prepare_additional_args(self, *args):
        """Prepare the arguments special to this class

        This function must take in the extra ``args`` input
        into :meth:`GBGPU.run_wave` and transform them as needed
        to input into the rest of the code. If using GPUs,
        this is where the parameters are copied to GPUs.

        Args:
            *args (tuple): Any additional args to be dealt with.

        Returns:
            Tuple: New args. In the rest of the code this is ``add_args``.

        """
        raise ValueError(
            "If providing more args than the base args, must be a class derived from GBGPUBase with an adjusted 'prepare_additional_args' method."
        )

    def special_get_N(
        self,
        amp,
        f0,
        T,
        *args,
        oversample=1,
    ):
        """Determine proper sampling rate in time domain for slow-part.

        Args:
            amp (double or 1D double np.ndarray): Amplitude parameter.
            f0 (double or 1D double np.ndarray): Initial frequency of gravitational
                wave in Hz.
            T (double): Observation time in seconds.
            *args (tuple): Args input for beyond-GBGPU functionality.
            oversample(int, optional): Oversampling factor compared to the determined ``N``
                value. Final N will be ``oversample * N``. This is only used if N is
                not provided. Default is ``1``.
        Returns:
            1D int32 xp.ndarray: Number of time-domain points recommended for each binary.

        """
        return get_N(amp, f0, T, oversample=oversample)
    
    def shift_frequency(self, fi, xi, *args):
        """Shift the evolution of the frequency in the slow part

        Args:
            fi (3D double xp.ndarray): Instantaneous frequencies of the
                wave before applying third-body effect at each spacecraft as a function of time.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            xi (3D double xp.ndarray): Time at each spacecraft.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            *args (tuple): Args returned from :meth:`prepare_additional_args`.

        Returns:
            3D double xp.ndarray: Updated frequencies with third-body effect.

        """
        return fi

    def add_to_argS(self, argS, f0, fdot, fddot, xi, *args):
        """Update ``argS`` in FastGB formalism for third-body effect

        ``argS`` is an effective phase that goes into ``kdotP`` in the construction
        of the slow part of the waveform. ``kdotP`` is then included directly
        in the transfer function. See :meth:`gbgpu.gbgpu.GBGPU._construct_slow_part`
        for the use of argS in the larger code.

        Args:
            argS (3D double xp.ndarray): Special phase evaluation that goes into ``kdotP``.
                Shape is ``(num binaries, 3 spacecraft, N)``.
            f0 (1D double np.ndarray): Initial frequency of gravitational
                wave in Hz.
            fdot (1D double np.ndarray): Initial time derivative of the
                frequency given as Hz/s.
            fddot (1D double np.ndarray): Initial second derivative with
                respect to time of the frequency given in Hz/s^2.
            xi (3D double xp.ndarray): Time at each spacecraft.
                The shape is ``(num binaries, 3 spacecraft, N)``.
            T (double): Observation time in seconds.
            *args (tuple): Args returned from :meth:`prepare_additional_args`.

        Returns:
            3D double xp.ndarray: Updated ``argS`` with third-body effect

        """
        return argS

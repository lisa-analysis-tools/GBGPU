"""Waveforms of galactic binaries in the frequency domain, and likelihoods with them.

:class:`GBGPU` makes the response of LISA to batches of circular binaries whose frequency changes
slowly. The response is the exact one of :class:`lisatools.response.tdionfly.GBTDIonTheFly`: moving
spacecraft, the light travel times of the orbits object, and unequal arms. It is computed at a few
hundred times, as a slow function on a carrier, and transformed with the start and the end of the
observation in closed form (:mod:`gbgpu.utils.transform`). The result is ``dt * rfft`` of the signal
in the time domain, on the ``N`` frequencies around the carrier. The CPU and the GPU run the same code.

:class:`GBGPUBase` has the machinery. A derived class adds physics to the phase of the signal with
three hooks (``prepare_additional_args``, ``special_get_N``, ``add_to_phasing``), as
:class:`gbgpu.thirdbody.GBGPUThirdBody` does.

Main entry points: :meth:`GBGPUBase.run_wave`, :meth:`GBGPUBase.generate_global_template`,
:meth:`GBGPUBase.fill_global_template`, :meth:`GBGPUBase.inject_signal`, :meth:`GBGPUBase.get_ll`,
:meth:`GBGPUBase.swap_likelihood_difference` and :meth:`GBGPUBase.information_matrix`. For many
likelihoods of the same data, use :class:`gbgpu.gbcomps.GBFDComputations` (frequency domain) or the
wavelet-domain classes of :mod:`gbgpu.gbcomps` and :mod:`gbgpu.gblookupcomputations`: their kernels
make the template and the inner product in one go.

GB parameters (the physical basis, in this column order everywhere in this module except the
5-column intrinsic layout of :meth:`GBGPUBase.get_fstat_ll`): ``amp``
(dimensionless strain amplitude), ``f0`` [Hz], ``fdot`` [Hz/s], ``fddot`` [Hz/s^2], ``phi0``,
``iota``, ``psi`` [rad], and the sky longitude / latitude ``lam``, ``beta`` [rad]. ``f0``,
``fdot``, ``fddot`` and ``phi0`` are defined at the start ``t0`` of the observation window, and
``amp`` too: the amplitude grows with the frequency as ``1 + 2/3 fdot / f0 t``. The
sky angles are read in the frame of the spacecraft positions of the orbits object
(:attr:`lisatools.detector.Orbits.frame`): with the ICRS L1 orbits of the global fit, ``lam`` is
the right ascension and ``beta`` the declination.

The phase convention is the one this class always had: a template carries ``exp(+i phi0)``. The rest
of the family has the opposite sign (LISA Data Challenges, JaxGB); ``flip_ref_phase=True`` gives that.

Example:
    .. code-block:: python

        import numpy as np
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.utils.constants import YRSID_SI
        from gbgpu.gbgpu import GBGPU

        gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")
        params = np.tile([2e-23, 2e-3, 7.5e-18, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], (10, 1))
        gb.run_wave(*params.T, T=1.0 * YRSID_SI, dt=10.0)
        gb.XYZf.shape  # (10, 3, gb.N)
"""

import abc
import contextlib
import functools
import warnings
from typing import Dict, Optional

import numpy as np

from lisatools.detector import EqualArmlengthOrbits, L1Orbits, Orbits
from lisatools.domains import FDSettings
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly, TDTDIonTheFly
from lisatools.sensitivity import SensitivityMatrixBase
from lisatools.utils.constants import AU_SI, C_SI, YRSID_SI
from lisatools.utils.utility import asnumpy

from .utils.citation import *
from .utils.parallelbase import GBGPUParallelModule
from .utils.transform import sample_positions, transform_on_carrier, window_values
from .utils.utility import *

#: Fewest and most times at which the slow function of a signal is computed.
FEWEST_POINTS, MOST_POINTS = 32, 65536

#: No spacecraft position or light travel time is read more than this before the time of the data [s].
LONGEST_DELAY = 100.0

#: Most times in one call of the response: its work space on a GPU is the shared memory of a block.
MOST_AT_ONCE = 2048


def num_slow_points(f0, fdot, fddot, T):
    """How many times are needed to describe the slow function of a signal.

    The slow function turns with the drift of the frequency, and with the Doppler shift of LISA's year,
    which has as many harmonics as radians of phase. The numbers are measured: with them the squared error
    of a waveform is below about ``1e-5`` of its power, from 0.4 to 30 mHz and from a month to two years, and
    ``3e-5`` at most for heavy binaries above 10 mHz, whose frequency drifts by more than 100 bins.

    Args:
        f0, fdot, fddot (np.ndarray): Frequency [Hz] and its derivatives.
        T (float): Observation time [s].

    Returns:
        np.ndarray: int64 numbers, from ``FEWEST_POINTS`` to ``MOST_POINTS``: multiples of 16, and of
        64 above 256, so that sources with about the same frequency share one FFT.
    """
    drift = np.abs(fdot) * T**2 + 0.5 * np.abs(fddot) * T**3
    doppler = 2 * np.pi * np.abs(f0) * AU_SI / C_SI * T / YRSID_SI
    points = 2.5 * drift + 2.0 * doppler + 20.0 * np.sqrt(doppler)
    step = np.where(points > 256, 64, 16)
    return np.clip(step * np.ceil(points / step), FEWEST_POINTS, MOST_POINTS).astype(np.int64)


def _num_samples(T, dt):
    """Number of whole time steps ``dt`` in ``T``. A tiny excess allows for the rounding of ``T / dt``."""
    number = int(T / dt + 1e-6)
    if number < 1:
        raise ValueError(f"T = {T} and dt = {dt} give no sample. Both are in seconds.")
    return number


def _no_effect(use_c_implementation):
    """Warn if a caller asks for the kernels that are gone."""
    if use_c_implementation:
        warnings.warn(
            "`use_c_implementation` has no effect any more: there is one waveform, on the CPU and on "
            "the GPU. The argument will be removed in gbgpu 2.3.",
            DeprecationWarning,
            stacklevel=3,
        )


def _noise_was_psd(method):
    """Let a caller still write ``psd=`` for the argument ``inverse_psd``."""

    @functools.wraps(method)
    def with_old_name(self, *args, **kwargs):
        if "psd" in kwargs:
            warnings.warn(
                "The argument `psd` is now called `inverse_psd`, because it always was the inverse. The old "
                "name will be removed in gbgpu 2.3.",
                DeprecationWarning,
                stacklevel=2,
            )
            if "inverse_psd" in kwargs:
                raise TypeError("Give `inverse_psd` only, not `psd` as well: they are the same argument.")
            kwargs["inverse_psd"] = kwargs.pop("psd")
        return method(self, *args, **kwargs)

    return with_old_name


class GBGPUBase(GBGPUParallelModule, abc.ABC):
    """Waveforms, injections and frequency-domain likelihoods for galactic binaries.

    Everything runs on the backend picked at construction (``numpy`` on ``gbgpu_cpu``, ``cupy`` on
    ``gbgpu_cuda*``), with the same code. The parameters and the response are described in the module
    docstring (:mod:`gbgpu.gbgpu`).

    To add an effect that changes the phase of the signal, derive a class and implement up to three
    hooks: ``prepare_additional_args(*args)`` (extra source parameters, after the 9 base ones),
    ``special_get_N(amp, f0, T, *args, oversample=...)`` (points per waveform) and
    ``add_to_phasing(phase, f0, fdot, fddot, t, *add_args)``. A class without ``add_to_phasing`` is a
    plain binary, :class:`GBGPU`. :class:`gbgpu.thirdbody.GBGPUThirdBody` adds a third body.

    Args:
        orbits: :class:`~lisatools.detector.Orbits` instance (e.g.
            :class:`~lisatools.detector.EqualArmlengthOrbits` or the global fit's
            :class:`~lisatools.detector.L1Orbits`) giving the spacecraft positions and the light
            travel times. Configured on assignment (``orbits._ensure_configured()``). Despite
            the ``Optional`` annotation, ``None`` raises ``ValueError``.
        force_backend (str | Backend | tuple, optional): Backend to run on. A bare flavor
            (``"cpu"``, ``"cuda11x"``, ``"cuda12x"``, ``"cuda13x"``, or the ``"cuda"`` /
            ``"gpu"`` aliases for the first available CUDA flavor) is prefixed with
            ``gbgpu_``; full names (``"gbgpu_cuda13x"``), a backend object or a
            ``(package, flavor)`` tuple are also accepted (see
            :class:`gbgpu.parallelbase.GBGPUParallelModule`). Default ``None`` takes the first
            loadable entry of :meth:`supported_backends`: a GPU if there is one, else the CPU.
        t0 (float, optional): Absolute time [s] of the start of the observation window, where the
            source parameters are defined. Default ``None`` uses
            ``orbits.sc_t0`` when the orbits have it (:class:`~lisatools.detector.L1Orbits`),
            else ``0.0`` (``Orbits.t0`` is not read).
        flip_ref_phase (bool, optional): If ``True``, the templates carry ``exp(-i phi0)``, as in the
            LISA Data Challenges, in JaxGB and in the rest of the family (see
            ``lisatools.sources.gb.waveform``). Default ``False``: ``exp(+i phi0)``.

    Raises:
        ValueError: If ``orbits`` is not an :class:`~lisatools.detector.Orbits` instance.

    Attributes:
        gpus (list[int] or None): CUDA device ids that hold the data of :meth:`get_ll`,
            :meth:`get_fstat_ll`, :meth:`swap_likelihood_difference` and the templates of
            :meth:`generate_global_template`. The waveforms are made on the first. ``None``
            (default) means one device, or the CPU. Set it after construction
            (``lisatools.globalfit.recipe`` sets the rank's GPU list).
        d_d (float or xp.ndarray or None): ``<d|d>`` term added in :meth:`get_ll`; must be
            set by the caller first. Default ``None``.
        t0_abs (float): Resolved absolute start time [s] (see ``t0``).
        flip_ref_phase (bool): See the argument.
        force_backend: The ``force_backend`` argument as given.
        XYZf (xp.ndarray): Set by :meth:`run_wave`: complex FD X, Y, Z templates, shape
            ``(num_bin, 3, N)``.
        AETf (xp.ndarray): Set by :meth:`run_wave`: complex FD A, E, T templates,
            ``A = (Z - X) / sqrt(2)``, ``E = (X - 2 Y + Z) / sqrt(6)``,
            ``T = (X + Y + Z) / sqrt(3)``, shape ``(num_bin, 3, N)``.
        start_inds (xp.ndarray): Set by :meth:`run_wave`: per-binary index of the first
            template bin on the ``df = 1 / T`` grid, ``rint(f0 * T) - N / 2``, shape
            ``(num_bin,)``. ``kmin`` is the same array.
        N (int): Points per template of the last :meth:`run_wave` call.
        num_bin (int): Number of binaries of the last call.
        df (float): Frequency resolution ``1 / T`` [Hz] of the last call.
        d_h, h_h (xp.ndarray): Complex per-binary ``<d|h>`` and ``<h|h>`` of the last
            :meth:`get_ll` (``d_h`` is ``|<d|h>|`` with ``phase_maximize=True``).
        phase_angle (xp.ndarray or None): Phase-maximizing rotation of the last
            :meth:`get_ll` / :meth:`swap_likelihood_difference` with ``phase_maximize``.
        A_max, psi_max, iota_max, phi0_max (xp.ndarray): F-statistic maximized extrinsic
            parameters of the last :meth:`get_fstat_ll`.

    Example:
        .. code-block:: python

            from lisatools.detector import EqualArmlengthOrbits
            from gbgpu.gbgpu import GBGPU

            gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"),
                       force_backend="cpu")
            gb.backend.name  # "gbgpu_cpu"
    """

    def __init__(self, orbits: Optional[Orbits | L1Orbits] = None, force_backend=None, t0=None, flip_ref_phase=False):
        self.force_backend = force_backend
        GBGPUParallelModule.__init__(self, force_backend=self.force_backend)

        self.d_d = None

        if not isinstance(orbits, (Orbits, L1Orbits)):
            raise ValueError(
                f"GBGPU needs the orbits of LISA, not {type(orbits).__name__}. For example "
                "GBGPU(orbits=EqualArmlengthOrbits()), with EqualArmlengthOrbits from lisatools.detector."
            )
        self.orbits = orbits

        # Which devices hold the data. `None`: the CPU, or the current GPU.
        self.gpus = None

        # Absolute start time of the observation: `t0`, else the `sc_t0` of the orbits.
        self.t0_abs = getattr(self.orbits, "sc_t0", 0.0) if t0 is None else t0
        self.flip_ref_phase = flip_ref_phase
        self._tdi_configs = {}

        if hasattr(self, "shift_frequency"):
            warnings.warn(
                f"{type(self).__name__}.shift_frequency is not called any more: the response takes the "
                "frequency from the phase that `add_to_phasing` returns.", DeprecationWarning, stacklevel=2,
            )

    @classmethod
    def supported_backends(cls):
        """Backend candidates for ``force_backend=None``, most preferred first.

        Returns:
            list[str]: ``gbgpu_cuda13x``, ``gbgpu_cuda12x``, ``gbgpu_cuda11x``, ``gbgpu_cpu``.
        """
        return [cls._BACKEND_PREFIX + "_" + flavor for flavor in cls.GPU_RECOMMENDED()]

    # `hasattr(self.xp, "cuda")` is False on the CPU, where the two helpers do nothing.

    def _xp_set_device(self, device) -> None:
        """Set the current CUDA device (``cupy.cuda.runtime.setDevice``); no-op on CPU."""
        if hasattr(self.xp, "cuda"):
            self.xp.cuda.runtime.setDevice(device)

    def _xp_device(self, device):
        """Return a ``cupy.cuda.Device(device)`` context manager on GPU, a null context on CPU."""
        if device is not None and hasattr(self.xp, "cuda"):
            return self.xp.cuda.Device(device)
        return contextlib.nullcontext()

    def _intra_split_index(self, index_arr, data_splits, gpu, num_per_gpu):
        """Intra-shard row index for each entry of ``index_arr`` on shard ``gpu``.

        The per-GPU buffers hold their rows in ascending global order, so the
        intra-shard index is the *rank* of the row among all rows that
        ``data_splits`` assigns to ``gpu``. Exact for uneven contiguous splits
        (``np.array_split`` with ``n % ngpus != 0``), where the legacy
        ``% num_per_gpu`` block trick misindexes every shard after the first.
        The modulo fallback only remains for callers passing no
        ``data_splits`` (single-buffer path, where rank == global index).

        Args:
            index_arr (xp.ndarray): Global row indices (into the full template / data set)
                of the binaries routed to ``gpu``.
            data_splits (xp.ndarray or None): Device id of every global row.
            gpu (int): The shard's device id.
            num_per_gpu (int): Block size for the modulo fallback.

        Returns:
            xp.ndarray: ``int32`` row indices local to the shard, same shape as ``index_arr``.
        """
        xp = self.xp
        if data_splits is None:
            return (index_arr % num_per_gpu).astype(np.int32)
        shard_rows = xp.where(xp.asarray(data_splits) == gpu)[0]
        return xp.searchsorted(shard_rows, xp.asarray(index_arr)).astype(np.int32)

    @property
    def get_ll_func(self):
        """Backend ``get_ll`` kernel (``GBGPUComputationWrap.get_ll``, gbgpu_utils); unused here."""
        return getattr(self.backend, 'get_ll')

    @property
    def fill_global_func(self):
        """Backend ``fill_global`` kernel (gbgpu_utils), used by :meth:`fill_global_template`."""
        return getattr(self.backend, 'fill_global')

    @property
    def orbits(self) -> Orbits:
        """The :class:`~lisatools.detector.Orbits` object giving positions and light travel times.

        The setter stores the object and calls ``orbits._ensure_configured()``; ``None``
        stores a default :class:`~lisatools.detector.EqualArmlengthOrbits` (unreachable
        from the constructor, which rejects ``None``) and a non-``Orbits`` value raises
        ``ValueError``.
        """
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
        self.orbits._ensure_configured()

    @property
    def citation(self):
        """str: BibTeX entries to cite: the GBGPU Zenodo record, Cornish & Littenberg 2007
        (the slow function on a carrier) and Robson et al. 2018 (third body)."""
        return zenodo + cornish_fastb + robson_triple

    # ------------------------------------------------------------------
    # The waveform
    # ------------------------------------------------------------------
    def prepare_additional_args(self, *args):
        """Hook: convert the extra :meth:`run_wave` arguments into ``add_args``.

        A derived class takes the extra ``*args`` given to :meth:`run_wave` (after the 9
        base parameters), converts units, copies them to the backend and returns the tuple
        that :meth:`add_to_phasing` receives as ``*add_args``. :meth:`run_wave` only calls it
        when ``args`` is non-empty.

        Args:
            *args: The extra per-binary parameters.

        Raises:
            ValueError: Always, on a class that has no extra parameters.
        """
        raise ValueError(
            "If providing more args than the base args, must be a class derived from GBGPUBase with an adjusted 'prepare_additional_args' method."
        )

    def special_get_N(self, amp, f0, T, *args, oversample=1):
        """Hook: number of points per binary when :meth:`run_wave` gets none.

        For a class with :meth:`add_to_phasing`, this is also the least number of times at which the
        extra phase is resolved.

        Args:
            amp (np.ndarray): Amplitudes.
            f0 (np.ndarray): Frequencies [Hz].
            T (float): Observation time [s].
            *args: The extra :meth:`run_wave` arguments (unused here).
            oversample (int, optional): Multiplier on ``N``. Default ``1``.

        Returns:
            np.ndarray: ``(num_bin,)`` int32 ``N`` from :func:`gbgpu.utils.utility.get_N`
            (frequency and observation-time bands, raised for loud sources when the LAT
            sensitivity is available, times ``oversample``, capped at 2048).
        """
        return get_N(amp, f0, T, oversample=oversample)

    def add_to_phasing(self, phase, f0, fdot, fddot, t, *args):
        """Hook: add an extra phase to the phase of the signal (nothing here).

        Args:
            phase (xp.ndarray): Phase of the signal at the Sun,
                ``phi0 + 2 pi (f0 t + fdot t^2 / 2 + fddot t^3 / 6)`` [rad],
                ``(num_bin, 1, number of times)``. More extra phase means a higher frequency.
            f0 (xp.ndarray): ``(num_bin,)`` frequencies [Hz].
            fdot (xp.ndarray): ``(num_bin,)`` frequency derivatives [Hz/s].
            fddot (xp.ndarray): ``(num_bin,)`` second derivatives [Hz/s^2].
            t (xp.ndarray): Times from the start of the observation [s], shape of ``phase``. They
                start before 0, because of the delays to the spacecraft, and 0 is one of them.
            *args: The ``add_args`` from :meth:`prepare_additional_args`.

        Returns:
            xp.ndarray: The phase with the effect, shape of ``phase``.
        """
        return phase

    def _tdi_config(self, tdi2):
        """The TDI combinations of the first or the second generation, on this backend."""
        if tdi2 not in self._tdi_configs:
            generation = "2nd generation" if tdi2 else "1st generation"
            self._tdi_configs[tdi2] = TDIConfig(generation, force_backend=self._flavor)
        return self._tdi_configs[tdi2]

    @property
    def _flavor(self):
        """The backend without the name of the package: ``"cpu"``, ``"cuda12x"``, ..."""
        return self.backend.name.split("_")[-1]

    def _slow_function(self, params, add_args, carrier, points, T, tdi2):
        """X, Y, Z without their carrier, from the start to the end.

        Args:
            params (xp.ndarray): ``(9, num_bin)`` parameters.
            add_args (tuple): Extra parameters of a derived class.
            carrier (xp.ndarray): ``(num_bin,)`` whole numbers of turns in ``T`` taken out.
            points (int): Number of time steps (see :func:`gbgpu.utils.transform.sample_positions`).
            T (float): Observation time [s].
            tdi2 (bool): Second-generation TDI.

        Returns:
            xp.ndarray: Complex ``(num_bin, 3, points + 5)``. The signal is twice the real part of this
            times the carrier.
        """
        xp, num_bin = self.xp, params.shape[1]
        amp, f0, fdot, fddot, phi0, iota, psi, lam, beta = params

        # The response reads the orbits up to LONGEST_DELAY before a time. Where they start later or
        # end earlier than that, the slow function is as good as the same.
        sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N = self.orbits.pycppdetector_args[:6]
        first = max(sc_t0, ltt_t0) + LONGEST_DELAY - self.t0_abs
        last = min(sc_t0 + sc_dt * (sc_N - 1), ltt_t0 + ltt_dt * (ltt_N - 1)) - 1.0 - self.t0_abs
        times = xp.clip(T * sample_positions(points, xp), float(first), float(last))

        settings = dict(tdi_config=self._tdi_config(tdi2), orbits=self.orbits, tdi_chan="XYZ",
                        force_backend=self._flavor)

        def without_carrier(out, times):
            phase = out.tdi_phase + out.phase_ref[:, None, :] - 2 * np.pi / T * carrier[:, None, None] * times
            return 0.5 * out.tdi_amp * xp.exp(1j * phase)

        phi0 = phi0 if not self.flip_ref_phase else -phi0
        if type(self).add_to_phasing is GBGPUBase.add_to_phasing:
            slow = []
            for part in xp.array_split(times, -(-len(times) // MOST_AT_ONCE)):
                response = GBTDIonTheFly(self.t0_abs + part, T, self.t0_abs, points / T, num_bin, **settings)
                slow.append(without_carrier(response(amp, f0, fdot, fddot, -phi0, iota, psi, lam, beta), part))
            return xp.concatenate(slow, axis=-1)

        # amplitude and phase as splines, from a light travel time to the Sun before the start on
        step = T / (4 * points)
        before = int(np.ceil((AU_SI / C_SI * 1.1 + 2 * LONGEST_DELAY) / step)) + 1
        t = step * xp.arange(-before, 4 * points + before + 1)
        t_all = xp.repeat(t[None, None, :], num_bin, axis=0)
        f0_, fdot_, fddot_ = f0[:, None, None], fdot[:, None, None], fddot[:, None, None]
        phase = phi0[:, None, None] + 2 * np.pi * t_all * (f0_ + t_all * (fdot_ / 2 + t_all * fddot_ / 6))
        phase = self.add_to_phasing(phase, f0, fdot, fddot, t_all, *add_args)
        amps = amp[:, None] * (1.0 + 2.0 / 3.0 * (fdot / f0)[:, None] * t)
        response = TDTDIonTheFly(
            self.t0_abs + times, amps, phase[:, 0], points / T, num_bin, t_input=self.t0_abs + t, **settings
        )
        return without_carrier(response(iota, psi, lam, beta), times)

    def _points_at_once(self):
        """Times of all sources together in one call of the response (memory: about 150 bytes each)."""
        return 2**18 if self.xp is np else 2**22

    def _default_N(self, params, args, T, oversample):
        """Points per template if the caller gives none, one number per source (host array).

        ``special_get_N``, at least doubled: the transform of a signal that starts and stops abruptly
        falls slowly on both sides. Never fewer than 256, nor than the signal needs.
        """
        amp, f0, fdot, fddot = [asnumpy(x) for x in params[:4]]
        N = self.special_get_N(amp, f0, T, *[asnumpy(a) for a in args], oversample=max(2, oversample))
        N = np.maximum(asnumpy(N), num_slow_points(f0, fdot, fddot, T))
        return np.maximum(N, 256).astype(np.int64)

    def _waves(self, params, args, N, num_samples, dt, tdi2=False, window=None, window_alpha=0.0, carrier=None):
        """X, Y, Z of all sources on ``N`` bins around their carriers.

        Args:
            params (xp.ndarray): ``(9, num_bin)`` parameters.
            args (tuple): Extra arguments of a derived class.
            N (int): Bins per template.
            num_samples (int): Samples of the data in the time domain.
            dt (float): Their time step [s].
            tdi2, window, window_alpha: As in :meth:`run_wave`.
            carrier (xp.ndarray, optional): ``(num_bin,)`` carrier bins. Default the nearest to ``f0``.

        Returns:
            tuple: ``(num_bin, 3, N)`` complex templates and ``(num_bin,)`` first bins.
        """
        xp, T = self.xp, num_samples * dt
        if window is None and window_alpha != 0.0:
            raise ValueError("`window_alpha` without a window has no meaning.")

        # For L1Orbits, use sc_t_base directly instead of t_base
        t_source = getattr(self.orbits, "sc_t_base", self.orbits.t_base)
        if self.t0_abs < t_source.min() or self.t0_abs + T > t_source.max():
            raise ValueError(
                f"Observation time window [{self.t0_abs:.2f}, {self.t0_abs + T:.2f}] "
                f"exceeds orbital data range [{t_source.min():.2f}, {t_source.max():.2f}]"
            )

        num_bin = params.shape[1]
        add_args = self.prepare_additional_args(*args) if args else ()
        points = num_slow_points(*asnumpy(params[1:4]), T)
        if type(self).add_to_phasing is not GBGPUBase.add_to_phasing:
            points = np.maximum(points, 2 * ((N + 1) // 2))  # N resolves the extra phase as well
        if window is not None and window_alpha > 0.0:
            # some more times, for the tapers (measured; the error stays below 1e-6)
            points = np.minimum(points + 64 * int(np.ceil(8.0 / window_alpha / 64)), MOST_POINTS)
        if carrier is None:
            carrier = xp.rint(params[1] * T).astype(int)

        out = xp.empty((num_bin, 3, N), dtype=complex)
        for num in np.unique(points).tolist():
            rows = np.flatnonzero(points == num)
            step = max(1, self._points_at_once() // (num + 5))
            for first in range(0, len(rows), step):
                here = xp.asarray(rows[first : first + step])
                extra = [a[here] if getattr(a, "shape", ())[:1] == (num_bin,) else a for a in add_args]
                slow = self._slow_function(params[:, here], extra, carrier[here], num, T, tdi2)
                if window is not None:
                    # the last sample of the data is at T - dt, where the window has its other end
                    slow *= window_values(sample_positions(num, xp) * T / (T - dt), window, window_alpha)
                out[here] = transform_on_carrier(slow, num_samples, T, N)
        return out, carrier - N // 2

    def _parameter_rows(self, params):
        """``(9, num_bin)`` float array on the backend, from 9 scalars or arrays."""
        params = [self.xp.atleast_1d(self.xp.asarray(x, dtype=float)) for x in params]
        num_bin = max(len(x) for x in params)
        return self.xp.stack([self.xp.broadcast_to(x, (num_bin,)) for x in params])

    def _from_table(self, params):
        """The same from a table with one row for each binary."""
        params = self.xp.asarray(params)
        if params.shape[-1:] != (9,):
            raise ValueError(
                "The parameters need one row for each binary and 9 columns (amp, f0, fdot, fddot, phi0, "
                f"iota, psi, lam, beta). Here the shape is {params.shape}."
            )
        return self._parameter_rows(params.T)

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
        N: Optional[int] = None,
        T: float = 4 * YRSID_SI,
        dt: float = 10.0,
        oversample: int = 1,
        tdi2: bool = False,
        tdi_channel_setup: str = "AE",
        use_c_implementation: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0
    ):
        """Generate the FD TDI templates of a batch of binaries.

        The templates are ``dt * rfft`` of the signal in the time domain, sampled every ``dt`` from
        ``t0`` on, on the ``N`` bins starting at ``start_inds = rint(f0 * T) - N / 2`` of the
        ``df = 1 / T`` grid. Results are stored on the object (nothing is returned).

        How many times the response is computed at follows from ``f0``, ``fdot``, ``fddot`` and ``T``
        (:func:`num_slow_points`), so ``N`` and ``oversample`` change the width of a template and not
        its accuracy. The signal starts and stops abruptly, and that gives it wide wings: about a
        thousandth of its power lies outside of 256 bins.

        Args:
            amp (float or np.ndarray): Dimensionless strain amplitude, scalar or shape
                ``(num_bin,)``. All parameters are made at least 1D and copied to the
                backend (``xp.asarray``).
            f0 (float or np.ndarray): GW frequency at ``t0_abs`` [Hz].
            fdot (float or np.ndarray): First frequency derivative [Hz/s].
            fddot (float or np.ndarray): Second frequency derivative [Hz/s^2].
            phi0 (float or np.ndarray): Initial GW phase [rad] (see ``flip_ref_phase``).
            iota (float or np.ndarray): Inclination [rad].
            psi (float or np.ndarray): Polarization angle [rad].
            lam (float or np.ndarray): Sky longitude [rad] in the orbits frame (ICRS right
                ascension with the global fit's L1 orbits).
            beta (float or np.ndarray): Sky latitude [rad] in the orbits frame (ICRS
                declination with L1 orbits).
            *args: Extra per-binary parameters of a derived class, passed to its
                ``prepare_additional_args`` / ``special_get_N`` (e.g. ``A2, varpi, e2, P2, T2``
                for :class:`gbgpu.thirdbody.GBGPUThirdBody`). Empty for :class:`GBGPU`.
            N: Bins per template, shared by the whole batch. Default ``None``: the largest that a
                binary of the batch asks for, which is twice ``special_get_N``
                (:func:`gbgpu.utils.utility.get_N` for :class:`GBGPU`), and at least 256.
            T: Observation time [s]. Truncated first to ``int(T / dt) * dt``. Default
                ``4 * YRSID_SI``.
            dt: Data sampling cadence [s]. Default ``10.0``.
            oversample: Multiplier on the automatic ``N`` (only used when ``N`` is
                ``None``). ``1`` counts as ``2``. Default ``1``.
            tdi2: Second-generation TDI. Default ``False`` (first generation).
            tdi_channel_setup: Not used: ``XYZf`` and ``AETf`` are always filled, with three
                channels each.
            use_c_implementation: Deprecated, no effect.
            window: Taper on the signal, ``"tukey"``, ``"planck"`` or ``None``
                (rectangular). Default ``None``.
            window_alpha: Taper parameter (Tukey alpha / Planck epsilon); must be ``0.0``
                when ``window`` is ``None``. Default ``0.0``.

        Raises:
            ValueError: If ``[t0_abs, t0_abs + T]`` exceeds the orbit time range
                (``orbits.sc_t_base`` when present, else ``orbits.t_base``), if
                ``*args`` is non-empty on :class:`GBGPU`, which has no extra parameters, or if
                ``window`` is ``None`` and ``window_alpha != 0``.
            KeyError: For an unknown ``window``.

        Note:
            Attributes set: ``XYZf`` and ``AETf``, complex ``xp`` arrays of shape
            ``(num_bin, 3, N)``; ``start_inds`` (= ``kmin``), ``(num_bin,)`` ints; ``N``,
            ``num_bin`` and ``df = 1 / T``.

        Example:
            .. code-block:: python

                import numpy as np
                from lisatools.detector import EqualArmlengthOrbits
                from lisatools.utils.constants import YRSID_SI
                from gbgpu.gbgpu import GBGPU

                gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"),
                           force_backend="cpu")
                params = np.tile([2e-23, 2e-3, 7.5e-18, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                                 (10, 1))  # (num_bin, 9)
                gb.run_wave(*params.T, T=1.0 * YRSID_SI, dt=10.0)
                A0 = gb.A[0]          # (N,) TDI A of the first binary
                f0_bins = gb.freqs[0]  # (N,) its frequencies [Hz]
        """
        _no_effect(use_c_implementation)
        params = self._parameter_rows((amp, f0, fdot, fddot, phi0, iota, psi, lam, beta))
        num_samples = _num_samples(T, dt)
        T = num_samples * dt
        if N is None:
            N = self._default_N(params, args, T, oversample).max()

        self.N, self.num_bin, self.df = int(N), params.shape[1], 1 / T
        self.XYZf, self.start_inds = self._waves(
            params, args, self.N, num_samples, dt, tdi2, window, window_alpha
        )
        self.kmin = self.start_inds
        self.AETf = self.xp.stack(AET(*self.XYZf.transpose(1, 0, 2)), axis=1)

    @property
    def X_out(self):
        """xp.ndarray: X of the last run, ``XYZf[:, 0].T.flatten()``, shape ``(N * num_bin,)``."""
        return self.XYZf[:, 0].T.flatten()

    @property
    def Y_out(self):
        """xp.ndarray: Y of the last run, ``XYZf[:, 1].T.flatten()``, shape ``(N * num_bin,)``."""
        return self.XYZf[:, 1].T.flatten()

    @property
    def Z_out(self):
        """xp.ndarray: Z of the last run, ``XYZf[:, 2].T.flatten()``, shape ``(N * num_bin,)``."""
        return self.XYZf[:, 2].T.flatten()

    @property
    def A_out(self):
        """xp.ndarray: A of the last run, ``AETf[:, 0].T.flatten()``, shape ``(N * num_bin,)``.

        This is the 1D layout :meth:`fill_global_template` accepts.
        """
        return self.AETf[:, 0].T.flatten()

    @property
    def E_out(self):
        """xp.ndarray: E of the last run, ``AETf[:, 1].T.flatten()``, shape ``(N * num_bin,)``."""
        return self.AETf[:, 1].T.flatten()

    @property
    def T_out(self):
        """xp.ndarray: T of the last run, ``AETf[:, 2].T.flatten()``, shape ``(N * num_bin,)``."""
        return self.AETf[:, 2].T.flatten()

    @property
    def A(self):
        """xp.ndarray: TDI A templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.AETf[:, 0]

    @property
    def E(self):
        """xp.ndarray: TDI E templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.AETf[:, 1]

    @property
    def T(self):
        """xp.ndarray: TDI T templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.AETf[:, 2]

    @property
    def X(self):
        """xp.ndarray: TDI X templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.XYZf[:, 0]

    @property
    def Y(self):
        """xp.ndarray: TDI Y templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.XYZf[:, 1]

    @property
    def Z(self):
        """xp.ndarray: TDI Z templates of the last :meth:`run_wave`, shape ``(num_bin, N)``."""
        return self.XYZf[:, 2]

    @property
    def freqs(self):
        """xp.ndarray: Frequencies [Hz] of each template bin, shape ``(num_bin, N)``.

        Bin ``k`` of binary ``i`` sits at ``(start_inds[i] + k) * df``.
        """
        freqs_out = (
            self.xp.arange(self.N)[None, :] + self.start_inds[:, None]
        ) * self.df
        return freqs_out

    # ------------------------------------------------------------------
    # Templates against data
    # ------------------------------------------------------------------
    def _channels(self, waves, tdi_channel_setup):
        """``waves``, ``(num_bin, 3, N)`` X, Y, Z, as the channels ``"XYZ"``, ``"AET"`` or ``"AE"``."""
        if tdi_channel_setup == "XYZ":
            return waves
        if tdi_channel_setup not in ("AET", "AE"):
            raise KeyError(f"tdi_channel_setup must be 'XYZ', 'AET' or 'AE', not {tdi_channel_setup!r}.")
        channels = AET(*waves.transpose(1, 0, 2))
        return self.xp.stack(channels[: len(tdi_channel_setup)], axis=1)

    def _use_main_device(self):
        """The waveforms are made on the first of ``gpus``."""
        if self.gpus is not None:
            self._xp_set_device(self.gpus[0])

    def _N_per_source(self, params, N, T, oversample):
        """Bins per template of every source as a host array: the caller's ``N`` or the automatic one."""
        if N is None:
            return self._default_N(params, (), T, oversample)
        return np.broadcast_to(asnumpy(N), (params.shape[1],)).astype(np.int64)

    def _batches(self, N):
        """Split the sources into batches with the same number of bins that fit into memory."""
        for num in np.unique(N).tolist():
            rows = np.flatnonzero(N == num)
            step = max(1, self._points_at_once() // num)
            for first in range(0, len(rows), step):
                yield num, self.xp.asarray(rows[first : first + step])

    def _split(self, arrays, shape, data_length):
        """The arrays of all devices as views ``(rows, *shape, data_length)``, and ``data_length``."""
        arrays = [arrays] if isinstance(arrays, self.xp.ndarray) else list(arrays)
        if arrays[0].ndim > 1:
            data_length = arrays[0].shape[-1]
        if data_length is None:
            raise ValueError("`data_length` is needed for data in one flat array.")
        size = int(np.prod(shape)) * data_length
        if len(arrays) != len(self.gpus or [None]) or any(a.size < size for a in arrays):
            raise ValueError(
                f"Got {len(arrays)} arrays for {len(self.gpus or [None])} device(s), the shortest with "
                f"{min(a.size for a in arrays)} values, where one row is {shape} channels of "
                f"{data_length} frequencies. A list holds one array per GPU, not one per channel; "
                "stack the channels into one array."
            )
        return [a.reshape((-1,) + shape + (data_length,)) for a in arrays], data_length

    def _noise(self, inverse_psd, tdi_channel_setup, data_length, T):
        """The inverse noise as :meth:`_split` gives the data, its length, and its first bin.

        ``inverse_psd`` is an array or a noise matrix of lisatools (see :meth:`get_ll`). The first bin is ``None``
        for an array: it starts where the data start.
        """
        nchannels = len(tdi_channel_setup)
        shape = (nchannels, nchannels) if tdi_channel_setup == "XYZ" else (nchannels,)
        if not isinstance(inverse_psd, SensitivityMatrixBase):
            arrays, data_length = self._split(inverse_psd, shape, data_length)
            # a few values are enough, and the median does not mind an infinite one at the frequency 0
            some = arrays[0].ravel()[:: max(1, arrays[0].size // 1000)]
            if 0.0 < float(self.xp.nanmedian(self.xp.abs(some))) < 1e-20:
                raise ValueError(
                    "The values of `inverse_psd` are far below 1, so this is the spectral density of the noise and "
                    "not its inverse. Give 1 / psd, or a noise matrix of lisatools, for example AE1SensitivityMatrix."
                )
            return arrays, data_length, None

        settings, channels = inverse_psd.basis_settings, tuple(inverse_psd.channel_shape)
        if not isinstance(settings, FDSettings):
            raise ValueError(f"The noise matrix has to be made with FDSettings, not with {type(settings).__name__}.")
        if abs(settings.df * T - 1) * settings.ind_max > 0.5:
            raise ValueError(
                f"The noise matrix has a frequency spacing of {settings.df:.6e} Hz. The templates have 1 / T = "
                f"{1 / T:.6e} Hz, where T is rounded down to a multiple of dt."
            )
        if len(channels) != len(shape) or channels[0] < nchannels or (len(shape) == 2 and channels != shape):
            raise ValueError(
                f"The noise matrix has the channels {channels}. tdi_channel_setup={tdi_channel_setup!r} needs "
                + ("the full matrix (3, 3), for example XYZ2SensitivityMatrix." if len(shape) == 2
                   else f"({nchannels},), for example {tdi_channel_setup}1SensitivityMatrix.")
            )
        if len(self.gpus or [None]) > 1:
            raise ValueError("With several GPUs the inverse noise has to be a list with one array for each of them.")
        inverse = inverse_psd.invC
        inverse = self.xp.asarray(asnumpy(inverse) if self.xp is np else inverse)
        return [inverse[None, :nchannels]], inverse.shape[-1], settings.ind_min

    def _rows_by_device(self, rows, data_splits):
        """Which sources have their data on which device: ``(number, device, sources, local rows)``."""
        gpus = self.gpus or [None]
        if len(gpus) == 1:
            yield 0, gpus[0], slice(None), rows
            return
        if data_splits is None:
            raise ValueError("`data_splits` is needed for data on several GPUs.")
        owner = self.xp.asarray(data_splits)[rows]
        for i, gpu in enumerate(gpus):
            here = self.xp.flatnonzero(owner == gpu)
            if len(here):
                yield i, gpu, here, self._intra_split_index(rows[here], data_splits, gpu, None)

    def _read(self, arrays, rows, data_splits, first, N):
        """``N`` values from ``first`` on of one row for each source; zero outside of the array.

        Returns ``(sources, channels ..., N)`` on the main device.
        """
        xp, parts = self.xp, []
        for i, gpu, here, local in self._rows_by_device(rows, data_splits):
            with self._xp_device(gpu):
                bins = xp.asarray(first[here])[:, None] + xp.arange(N)
                inside = (bins >= 0) & (bins < arrays[i].shape[-1])
                cut = arrays[i][xp.asarray(local)[:, None], ..., xp.where(inside, bins, 0)]
                parts.append((here, xp.moveaxis(cut * inside.reshape(inside.shape + (1,) * (cut.ndim - 2)), 1, -1)))
        if len(parts) == 1:
            return xp.asarray(parts[0][1])
        out = xp.empty((len(rows),) + parts[0][1].shape[1:], dtype=parts[0][1].dtype)
        for here, cut in parts:
            out[here] = xp.asarray(cut)
        return out

    def _products(self, noise, df, *pairs):
        """``4 df sum conj(a) noise b`` for every pair ``(a, b)`` of arrays ``(sources, channels, N)``."""
        out = []
        for a, b in pairs:
            if noise.ndim == 4:
                weighted = self.xp.einsum("bcdk,bdk->bck", noise, b)
            else:
                weighted = noise * b
            out.append(4.0 * df * (a.conj() * weighted).sum(axis=(1, 2)))
        return out

    def _data_reader(self, data, inverse_psd, tdi_channel_setup, num_bin, start_freq_ind, data_index, noise_index,
                     data_length, data_splits, T):
        """Prepare the data and noise of a likelihood method (arguments: see :meth:`get_ll`).

        Returns a function of ``(sources, first bins, N)`` that gives the data and the inverse noise of
        these sources on the bins of their templates, zero where there are no data.
        """
        xp, nchannels = self.xp, len(tdi_channel_setup)
        data, data_length = self._split(data, (nchannels,), data_length)
        noise, _, noise_start = self._noise(inverse_psd, tdi_channel_setup, data_length, T)
        data_index, noise_index = [
            xp.zeros(num_bin, dtype=int) if i is None else xp.asarray(i) for i in (data_index, noise_index)
        ]
        starts = xp.asarray(start_freq_ind)
        starts = starts[data_index] if starts.ndim else xp.full(num_bin, int(starts))

        def read(here, first, N):
            from_data = first - starts[here]
            from_noise = from_data if noise_start is None else first - noise_start
            return (self._read(data, data_index[here], data_splits, from_data, N),
                    self._read(noise, noise_index[here], data_splits, from_noise, N))

        return read

    @_noise_was_psd
    def get_ll(
        self,
        params,
        data_minus_template,
        inverse_psd,
        start_freq_ind=0,
        data_index=None,
        noise_index=None,
        adjust_inplace=False,
        use_c_implementation=False,
        N=None,
        T=4 * YRSID_SI,
        dt=10.0,
        data_length=None,
        data_splits=None,
        phase_maximize=False,
        tdi_channel_setup="AE",
        num_per_gpu=None,
        oversample=1,
        return_cupy=False,
        tdi2: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0
    ):
        """Batched FD log-likelihood of GB templates against residual data.

        Set the attribute ``d_d``, the product ``<d|d>`` of the data, before the first call.
        The noise is a noise matrix of lisatools, which has its inverse and its frequencies with it, or an
        array with the INVERSE of the spectral density.

        The templates are those of :meth:`run_wave`. The inner products are
        ``<d|h> = 4 df sum_k conj(d_k) h_k inverse_psd_k`` and ``<h|h>`` (per channel
        for ``"AE"`` / ``"AET"``, over the full channel matrix for ``"XYZ"``), ``df = 1 / T``. Bins of a
        template outside of the data do not count. For many likelihoods on a GPU,
        :meth:`gbgpu.gbcomps.GBFDComputations.get_ll_fd` is faster.

        Args:
            params (xp.ndarray): ``(num_bin, 9)`` physical parameters, columns
                ``(amp, f0, fdot, fddot, phi0, iota, psi, lam, beta)`` (see the module
                docstring).
            data_minus_template (xp.ndarray or list): Complex residual data. One array, or a
                list with one array per device of ``gpus``. Each is ``(nchannels,
                data_length)`` (one data row), ``(num_data, nchannels, data_length)``, or the
                flat 1D form of the latter (then ``data_length`` is required). ``nchannels`` is
                2 for ``"AE"``, else 3.
            inverse_psd (SensitivityMatrix, xp.ndarray or list): The noise. Either a noise matrix of
                lisatools on :class:`~lisatools.domains.FDSettings` with ``df = 1 / T``, such as
                :class:`~lisatools.sensitivity.AE1SensitivityMatrix` (``"XYZ"``: a full matrix, such as
                :class:`~lisatools.sensitivity.XYZ2SensitivityMatrix`). Its frequencies are its own, so it
                may start elsewhere than the data. Or an array with the INVERSE PSD on the frequencies of the data
                (``"AE"`` / ``"AET"``: ``(nchannels, data_length)`` or
                ``(num_psd, nchannels, data_length)``; ``"XYZ"``, the inverse cross-spectral matrix:
                ``(3, 3, data_length)`` or ``(num_psd, 3, 3, data_length)``), or
                flat 1D. Same list-per-device convention. Frequencies without noise do not count.
            start_freq_ind (int or xp.ndarray, optional): Index on the ``df`` grid of the
                first bin of the data rows: an int for all rows, or an array of length
                ``num_data``. Default ``0``.
            data_index (xp.ndarray, optional): ``(num_bin,)`` data row of each binary, counted over
                all devices. Default ``None`` (all row 0).
            noise_index (xp.ndarray, optional): ``(num_bin,)`` noise row of each binary, counted in the
                same way, for arrays. Default ``None`` (all row 0).
            adjust_inplace (bool, optional): Ignored.
            use_c_implementation (bool, optional): Deprecated, no effect.
            N (int or xp.ndarray, optional): Bins per template: one int, or ``(num_bin,)``.
                Default ``None``: automatic, for each binary, as in :meth:`run_wave`.
            T (float, optional): Observation time [s], truncated to ``int(T / dt) * dt``. Default
                ``4 * YRSID_SI``.
            dt (float, optional): Sampling cadence [s]. Default ``10.0``.
            data_length (int, optional): Bins per data row; required for flat 1D inputs,
                otherwise read from the array shapes.
            data_splits (xp.ndarray, optional): Device id of every row of the data and the noise.
                Required for several ``gpus``, else not used.
            phase_maximize (bool, optional): Replace ``<d|h>`` by ``|<d|h>|`` (analytic
                maximization over ``phi0``); the rotation is stored on ``phase_angle`` and
                the complex value on ``non_marg_d_h`` (host). Default ``False``.
            tdi_channel_setup (str, optional): ``"AE"``, ``"AET"`` or ``"XYZ"``. Default
                ``"AE"``.
            num_per_gpu (int, optional): Ignored.
            oversample (int, optional): Multiplier on the automatic ``N``. Default ``1``.
            return_cupy (bool, optional): Return the backend array instead of a host one.
                Default ``False``.
            tdi2: Second-generation TDI. Default ``False``.
            window: ``"tukey"``, ``"planck"`` or ``None``. Default ``None``.
            window_alpha: Taper parameter; ``0.0`` when ``window`` is ``None``.

        Returns:
            np.ndarray: ``(num_bin,)`` float values of ``-0.5 * Re(d_d + <h|h> - 2 <d|h>)``
            (an ``xp`` array with ``return_cupy=True``). The complex ``d_h`` / ``h_h`` are kept
            on the object.

        Raises:
            ValueError: If ``self.d_d`` is ``None``, arrays are too short for one row, the noise matrix does not
                fit to the templates, or an array has the spectral density itself.
            KeyError: For an unknown ``window`` or ``tdi_channel_setup``.

        Example:
            .. code-block:: python

                import numpy as np
                from lisatools.detector import EqualArmlengthOrbits
                from lisatools.domains import FDSettings
                from lisatools.sensitivity import AE1SensitivityMatrix
                from gbgpu.gbgpu import GBGPU

                orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
                gb = GBGPU(orbits=orbits, force_backend="cpu")
                T, dt = 3.15e7, 10.0
                binary = np.array([1e-22, 4e-3, 1.7e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3])

                # the data: A and E at the frequencies 0, 1/T, 2/T, ... up to 5 mHz
                data = np.array(gb.inject_signal(*binary, fmax=5e-3, T=T, dt=dt))
                fd = FDSettings(N=data.shape[1], df=1 / T, force_backend="cpu")
                noise = AE1SensitivityMatrix(fd, stochastic_params=(T,))

                many = np.tile(binary, (1000, 1))  # one row for each binary
                many[:, 1] += np.linspace(-1, 1, 1000) / T
                gb.d_d = 4 / T * np.sum(np.abs(data) ** 2 * noise.invC)
                ll = gb.get_ll(many, data, noise, T=T, dt=dt)  # 0 would be a perfect template
        """
        _no_effect(use_c_implementation)
        if self.d_d is None:
            raise ValueError(
                "Set the attribute d_d first, the product <d|d> of the data with themselves. With the "
                "channels A and E it is 4 / T * np.sum(np.abs(data) ** 2 * inverse_psd), and with a noise matrix "
                "its attribute invC in place of inverse_psd. d_d = 0.0 leaves out this constant."
            )
        self._use_main_device()
        xp, num_samples = self.xp, _num_samples(T, dt)
        T = num_samples * dt
        params = self._from_table(params)
        self.num_bin = num_bin = params.shape[1]
        read = self._data_reader(data_minus_template, inverse_psd, tdi_channel_setup, num_bin, start_freq_ind,
                                 data_index, noise_index, data_length, data_splits, T)

        d_h, h_h = xp.zeros((2, num_bin), dtype=complex)
        for num, here in self._batches(self._N_per_source(params, N, T, oversample)):
            wave, first = self._waves(params[:, here], (), num, num_samples, dt, tdi2, window, window_alpha)
            wave = self._channels(wave, tdi_channel_setup)
            data, noise = read(here, first, num)
            d_h[here], h_h[here] = self._products(noise, 1 / T, (data, wave), (wave, wave))

        self.phase_angle = None
        if phase_maximize:
            self.non_marg_d_h = asnumpy(d_h)
            # d_h * exp(-1j * phase_angle) is real and positive. Callers subtract this from the
            # sampling-basis phi0 on accept.
            self.phase_angle = xp.angle(d_h)
            d_h = xp.abs(d_h)

        # store these likelihood terms for later if needed
        self.h_h = h_h
        self.d_h = d_h

        like_out = -1.0 / 2.0 * (self.d_d + h_h - 2 * d_h).real
        return like_out if return_cupy else asnumpy(like_out)

    @_noise_was_psd
    def get_fstat_ll(
        self,
        params,
        data_minus_template,
        inverse_psd,
        start_freq_ind=0,
        data_index=None,
        noise_index=None,
        adjust_inplace=False,
        use_c_implementation=False,
        N=None,
        T=4 * YRSID_SI,
        dt=10.0,
        data_length=None,
        data_splits=None,
        phase_maximize=False,
        tdi_channel_setup="AE",
        num_per_gpu=None,
        oversample=1,
        return_cupy=False,
        tdi2: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0
    ):
        """Batched FD F-statistic of GB templates against residual data.

        The four F-statistic basis filters ``A_i`` share the binary's
        ``(f0, fdot, fddot, lam, beta)``. With ``N_i = <d|A_i>`` and ``M_ij = <A_i|A_j>`` (inner product
        as in :meth:`get_ll`) the statistic is ``N^T M^-1 N``; the amplitudes ``a = M^-1 N`` are
        also turned into the maximizing ``A_max``, ``psi_max`` (mod pi), ``iota_max``
        (mod pi) and ``phi0_max`` (mod 2 pi), stored on the object. FD only: a global fit with wavelets has
        ``GBWDMComputations.get_fstat_ll_wdm``.

        Args:
            params (xp.ndarray): ``(num_bin, 5)`` intrinsic parameters
                ``(f0 [Hz], fdot [Hz/s], fddot [Hz/s^2], lam, beta)`` (sky in the orbits
                frame). Not the 9-column layout of :meth:`get_ll`.
            data_minus_template (xp.ndarray or list): As in :meth:`get_ll`.
            inverse_psd (SensitivityMatrix, xp.ndarray or list): The noise, as in :meth:`get_ll`.
            start_freq_ind, data_index, noise_index: As in :meth:`get_ll`.
            T, dt, data_length, data_splits, tdi_channel_setup: As in :meth:`get_ll`.
            return_cupy, tdi2, window, window_alpha: As in :meth:`get_ll`.
            adjust_inplace, use_c_implementation, phase_maximize, num_per_gpu: Ignored.
            N (int or xp.ndarray, optional): Bins per template. Default ``None``: automatic.
            oversample (int, optional): Multiplier on the automatic ``N``. Default ``1``.

        Returns:
            np.ndarray: ``(num_bin,)`` float ``N^T M^-1 N`` per binary (an ``xp`` array with
            ``return_cupy=True``).
        """
        _no_effect(use_c_implementation)
        self._use_main_device()
        xp, num_samples = self.xp, _num_samples(T, dt)
        T = num_samples * dt
        f0, fdot, fddot, lam, beta = xp.asarray(params).T
        self.num_bin = num_bin = len(f0)
        read = self._data_reader(data_minus_template, inverse_psd, tdi_channel_setup, num_bin, start_freq_ind,
                                 data_index, noise_index, data_length, data_splits, T)

        # The filters A^{i} of Cornish & Crowder '05: iota = pi/2, A = 2, and
        # (psi, phase) = (0, 0), (pi/4, pi), (0, 3 pi/2), (pi/4, pi/2)
        sign = -1.0 if self.flip_ref_phase else 1.0
        filters = [
            self._parameter_rows((2.0, f0, fdot, fddot, sign * phase, np.pi / 2, psi, lam, beta))
            for psi, phase in ((0.0, 0.0), (np.pi / 4, np.pi), (0.0, 3 * np.pi / 2), (np.pi / 4, np.pi / 2))
        ]
        # the automatic length of a quiet source
        quiet = self._parameter_rows((1e-25, f0, fdot, fddot))
        M_mat, N_arr = xp.zeros((num_bin, 4, 4)), xp.zeros((num_bin, 4))
        for num, here in self._batches(self._N_per_source(quiet, N, T, oversample)):
            waves = []
            for one in filters:
                wave, first = self._waves(one[:, here], (), num, num_samples, dt, tdi2, window, window_alpha)
                waves.append(self._channels(wave, tdi_channel_setup))
            data, noise = read(here, first, num)
            for i, wave in enumerate(waves):
                products = self._products(noise, 1 / T, (data, wave), *[(wave, other) for other in waves[i:]])
                N_arr[here, i] = products[0].real
                for j, product in enumerate(products[1:], start=i):
                    M_mat[here, i, j] = M_mat[here, j, i] = product.real

        a_i = xp.linalg.solve(M_mat, N_arr[..., None])[..., 0]
        fstat_logl = (a_i * N_arr).sum(axis=1)

        a1, a2, a3, a4 = a_i.T
        A_plus = (
            xp.sqrt((a1 + a4) ** 2 + (a2 - a3) ** 2)
            + xp.sqrt((a1 - a4) ** 2 + (a2 + a3) ** 2)
        )

        A_cross = (
            xp.sqrt((a1 + a4) ** 2 + (a2 - a3) ** 2)
            - xp.sqrt((a1 - a4) ** 2 + (a2 + a3) ** 2)
        )

        self.A_max = (A_plus + xp.sqrt(A_plus ** 2 - A_cross ** 2)) / 2.
        self.psi_max = (0.5 * xp.arctan2(A_plus * a4 - A_cross * a1, -(A_cross * a2 + A_plus * a3))) % (np.pi)
        self.iota_max = xp.arccos(-A_cross / (A_plus + xp.sqrt(A_plus ** 2 - A_cross ** 2))) % (np.pi)
        c = xp.sign(xp.sin(2. * self.psi_max))
        self.phi0_max = xp.arctan2(c * (A_plus * a4 - A_cross * a1), -c * (A_cross * a2 + A_plus * a3)) % (2 * np.pi)

        return fstat_logl if return_cupy else asnumpy(fstat_logl)

    def fill_global_template(
        self, group_index, templates, A, E, start_inds, N=None, start_freq_ind=0
    ):
        """Add already generated A / E waveforms into global template buffers.

        Takes waveforms in hand (``A``, ``E``, ``start_inds``, e.g. from :meth:`run_wave`)
        and their grouping index and adds each one into its template row with the backend
        ``fill_global`` kernel (gbgpu_utils). To build the waveforms as well, use
        :meth:`generate_global_template`.

        Args:
            group_index (xp.ndarray): ``(num_bin,)`` template row each binary is added to
                (cast to int32).
            templates (xp.ndarray): Complex buffer ``(num_templates, nchannels,
                data_length)`` on the backend, updated in place; only channels 0 and 1 (A, E)
                are written (``nchannels > 2`` warns).
            A (xp.ndarray): TDI A of each binary, ``(num_bin, N)``, or the 1D layout of
                :attr:`A_out` (``(num_bin, N).T.flatten()``).
            E (xp.ndarray): TDI E, same layout as ``A``.
            start_inds (xp.ndarray): ``(num_bin,)`` index of each waveform's first bin on the
                full ``df`` grid (:attr:`start_inds` after :meth:`run_wave`).
            N (int, optional): Waveform length; required when ``A`` / ``E`` are 1D, read
                from the shape when 2D. Default ``None``.
            start_freq_ind (int, optional): Index on the full grid of the first bin of
                ``templates``. Default ``0``.

        Raises:
            ValueError: If ``nchannels < 2``, ``A`` / ``E`` have more than 2 dimensions, or
                1D waveforms come without ``N``.
            TypeError: If ``templates`` is not an array of this backend (numpy vs cupy).
        """

        # get shape of information
        total_groups, nchannels, data_length = templates.shape
        group_index = self.xp.asarray(group_index, dtype=self.xp.int32)
        self.num_bin = num_bin = len(group_index)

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
        templates[:, 0] += template_A.reshape(total_groups, data_length)
        templates[:, 1] += template_E.reshape(total_groups, data_length)

    def generate_global_template(
        self,
        params,
        group_index,
        templates,
        start_freq_ind=0,
        use_c_implementation=False,
        N=None,
        T=4 * YRSID_SI,
        dt=10.0,
        batch_size=None,
        oversample=1,
        data_length=None,
        tdi_channel_setup="AE",
        data_splits=None,
        num_per_gpu=None,
        factors=None,
        tdi2: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0,
        **kwargs,
    ):
        """Generate FD templates from parameters and add them into global template buffers.

        Adds ``factors[i] * h_i``, with the templates of :meth:`run_wave`, into row
        ``group_index[i]`` of ``templates``, whose first bin is ``start_freq_ind``. Bins of a template
        outside of the buffer are left out. With several ``gpus``, a row lies on the device that
        ``data_splits`` names. Used by the FD branches of
        ``lisatools.globalfit.recipe`` and by ``lisatools.sources.gb.waveform.GBXYZTDIWaveform``;
        not by the WDM global fit.

        Args:
            params (xp.ndarray): ``(num_bin, 9)`` physical parameters (module docstring).
            group_index (xp.ndarray): ``(num_bin,)`` template row of each binary, counted over all
                devices.
            templates (xp.ndarray or list): Complex128 buffer(s) updated in place: one
                array, or one per device of ``gpus``. Each is ``(nchannels, data_length)``
                (one template), ``(num_templates, nchannels, data_length)``, or flat 1D (then
                ``data_length`` is required). Must be C-contiguous.
            start_freq_ind (int or xp.ndarray, optional): Index on the ``df = 1 / T`` grid of
                the first bin of the template rows: an int, or one for each row.
                Default ``0``.
            use_c_implementation (bool, optional): Deprecated, no effect.
            N (int or xp.ndarray, optional): Bins per template, one int or ``(num_bin,)``.
                Default ``None``: automatic, for each binary, as in :meth:`run_wave`.
            T (float, optional): Observation time [s], truncated to ``int(T / dt) * dt``.
                Default ``4 * YRSID_SI``.
            dt (float, optional): Sampling cadence [s]. Default ``10.0``.
            batch_size (int, optional): Ignored.
            oversample (int, optional): Multiplier on the automatic ``N``. Default ``1``.
            data_length (int, optional): Bins per template row; required for flat buffers.
            tdi_channel_setup (str, optional): ``"AE"`` (2 channels), ``"AET"`` or
                ``"XYZ"`` (3 channels). Default ``"AE"``.
            data_splits (xp.ndarray, optional): Device id of every template row. Required for
                several ``gpus``, else not used.
            num_per_gpu (int, optional): Ignored: ``data_splits`` says all.
            factors (xp.ndarray, optional): ``(num_bin,)`` float64 multipliers. Default
                ``None`` (ones).
            tdi2: Second-generation TDI. Default ``False``.
            window: ``"tukey"``, ``"planck"`` or ``None``. Default ``None``.
            window_alpha: Taper parameter; ``0.0`` when ``window`` is ``None``.
            **kwargs: Ignored.

        Raises:
            KeyError: For an unknown ``window`` or ``tdi_channel_setup``.
            ValueError: For buffers that are too short, or not C-contiguous.

        Example:
            .. code-block:: python

                import numpy as np
                from lisatools.detector import EqualArmlengthOrbits
                from lisatools.utils.constants import YRSID_SI
                from gbgpu.gbgpu import GBGPU

                gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"),
                           force_backend="cpu")
                dt = 10.0
                num_samples = int(YRSID_SI / dt)
                data_length = num_samples // 2 + 1
                params = np.array([[2e-23, 2e-3, 7.5e-18, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]])
                template = np.zeros(3 * data_length, dtype=np.complex128)
                gb.generate_global_template(
                    params, np.zeros(1, dtype=np.int32), template, T=num_samples * dt, dt=dt,
                    tdi_channel_setup="XYZ", tdi2=True, data_length=data_length,
                )
                xyz = template.reshape(3, data_length)
        """
        _no_effect(use_c_implementation)
        self._use_main_device()
        xp, num_samples = self.xp, _num_samples(T, dt)
        T = num_samples * dt
        params = self._from_table(params)
        self.num_bin = num_bin = params.shape[1]

        for one in [templates] if isinstance(templates, xp.ndarray) else templates:
            if not one.flags.c_contiguous:
                raise ValueError("The template buffers must be C-contiguous: they are filled in place.")
        buffers, data_length = self._split(templates, (len(tdi_channel_setup),), data_length)
        group_index = xp.asarray(group_index)
        starts = xp.asarray(start_freq_ind)
        starts = starts[group_index] if starts.ndim else xp.full(num_bin, int(starts))
        factors = xp.ones(num_bin) if factors is None else xp.asarray(factors)

        for num, here in self._batches(self._N_per_source(params, N, T, oversample)):
            waves, first = self._waves(params[:, here], (), num, num_samples, dt, tdi2, window, window_alpha)
            waves = self._channels(waves, tdi_channel_setup) * factors[here][:, None, None]
            bins = (first - starts[here])[:, None] + xp.arange(num)
            for i, gpu, sources, rows in self._rows_by_device(group_index[here], data_splits):
                with self._xp_device(gpu):
                    k = xp.asarray(bins[sources])
                    inside = (k >= 0) & (k < data_length)
                    add = xp.asarray(waves[sources]) * inside[:, None, :]
                    place = (xp.asarray(rows)[:, None, None], xp.arange(add.shape[1])[:, None],
                             xp.where(inside, k, 0)[:, None, :])
                    xp.add.at(buffers[i], place, add)

    @_noise_was_psd
    def swap_likelihood_difference(
        self,
        params_remove,
        params_add,
        data_minus_template,
        inverse_psd,
        start_freq_ind=0,
        data_index=None,
        noise_index=None,
        adjust_inplace=False,
        use_c_implementation=False,
        N=None,
        T=4 * YRSID_SI,
        dt=10.0,
        oversample=1,
        data_length=None,
        data_splits=None,
        phase_maximize=False,
        tdi_channel_setup="AE",
        num_per_gpu=None,
        tdi2: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0,
        **kwargs,
    ):
        """Log-likelihood change of swapping one source for another, batched.

        Makes both templates per row and computes ``<d|h_rem>``, ``<d|h_add>``, ``<h_rem|h_rem>``,
        ``<h_add|h_add>`` and ``<h_rem|h_add>`` (inner product as in :meth:`get_ll`). With
        ``data_minus_template`` the current residual ``r`` (data minus a model that
        contains ``h_rem``), the result is the change from replacing ``h_rem`` by
        ``h_add`` in the model:

        ``-1/2 Re(<h_add|h_add> + <h_rem|h_rem> - 2 <h_rem|h_add> - 2 <r|h_add> + 2 <r|h_rem>)``.

        The LAT caller is ``gathergalaxy`` (not on the global-fit path).

        Args:
            params_remove (xp.ndarray): ``(num_bin, 9)`` parameters of the sources taken out.
            params_add (xp.ndarray): ``(num_bin, 9)`` parameters of the sources put in.
            data_minus_template, inverse_psd: As in :meth:`get_ll`.
            start_freq_ind, data_index, noise_index, T, dt, data_length: As in
                :meth:`get_ll`.
            data_splits, tdi_channel_setup, tdi2, window, window_alpha: As in :meth:`get_ll`.
            adjust_inplace, num_per_gpu: Ignored.
            **kwargs: Ignored.
            use_c_implementation (bool, optional): Deprecated, no effect.
            N (int or xp.ndarray, optional): Bins per template. Default ``None``: automatic, the
                larger one of the two sources.
            oversample (int, optional): Multiplier on the automatic ``N``. Default ``1``.
            phase_maximize (bool, optional): Rotate the ``h_add`` terms by the phase
                ``arg(<r|h_add> + <h_rem|h_add>)`` that maximizes the result (stored on
                ``phase_angle``). Default ``False``.

        Returns:
            np.ndarray: ``(num_bin,)`` float log-likelihood differences (host). The five
            complex inner products stay on the object (``d_h_remove``, ``d_h_add``,
            ``remove_remove``, ``add_add``, ``add_remove``).

        Raises:
            ValueError: If arrays are too short for one row.
            KeyError: For an unknown ``window`` or ``tdi_channel_setup``.
        """
        _no_effect(use_c_implementation)
        self._use_main_device()
        xp, num_samples = self.xp, _num_samples(T, dt)
        T = num_samples * dt
        params = [self._from_table(p) for p in (params_remove, params_add)]
        self.num_bin = num_bin = params[1].shape[1]
        read = self._data_reader(data_minus_template, inverse_psd, tdi_channel_setup, num_bin, start_freq_ind,
                                 data_index, noise_index, data_length, data_splits, T)

        d_h_remove, d_h_add, remove_remove, add_add, add_remove = xp.zeros((5, num_bin), dtype=complex)
        N = np.maximum(*[self._N_per_source(p, N, T, oversample) for p in params])
        for num, here in self._batches(N):
            (remove, first_remove), (add, first_add) = [
                self._waves(p[:, here], (), num, num_samples, dt, tdi2, window, window_alpha) for p in params
            ]
            remove, add = [self._channels(wave, tdi_channel_setup) for wave in (remove, add)]
            data, noise = read(here, first_remove, num)
            d_h_remove[here], remove_remove[here] = self._products(noise, 1 / T, (data, remove), (remove, remove))
            data, noise = read(here, first_add, num)
            # the first template on the bins of the second
            bins = (first_add - first_remove)[:, None] + xp.arange(num)
            inside = (bins >= 0) & (bins < num)
            bins = xp.broadcast_to(xp.where(inside, bins, 0)[:, None, :], remove.shape)
            remove = xp.take_along_axis(remove, bins, axis=-1) * inside[:, None, :]
            d_h_add[here], add_add[here], add_remove[here] = self._products(
                noise, 1 / T, (data, add), (add, add), (remove, add)
            )

        if phase_maximize:
            self.phase_angle = xp.angle(d_h_add + add_remove)
            self.non_marg_d_h_add = asnumpy(d_h_add)
            self.non_marg_add_remove = asnumpy(add_remove)
            d_h_add = d_h_add * xp.exp(-1j * self.phase_angle)
            add_remove = add_remove * xp.exp(-1j * self.phase_angle)

        self.d_h_remove = d_h_remove
        self.d_h_add = d_h_add
        self.add_remove = add_remove
        self.remove_remove = remove_remove
        self.add_add = add_add

        ll_diff = -1 / 2 * (-2 * d_h_add + 2 * d_h_remove - 2 * add_remove + add_add + remove_remove).real
        return asnumpy(ll_diff)

    def inject_signal(self, *args, fmax=None, T=4.0 * YRSID_SI, dt=10.0, **kwargs):
        """Place one binary's A and E templates on a zero-filled FD grid ``[0, fmax]``.

        Runs :meth:`run_wave` and writes the first binary's A / E into
        host arrays on the frequencies ``arange(0, fmax + df, df)``, ``df = 1 / T`` (``T``
        truncated to ``int(T / dt) * dt``), at bins ``start_inds[0]`` to
        ``start_inds[0] + N``. What lies outside of the grid is left out.

        Args:
            *args: The source parameters of :meth:`run_wave` (``amp, f0, fdot, fddot, phi0,
                iota, psi, lam, beta`` plus any derived-class extras), scalars or length-1
                arrays.
            fmax (float, optional): Highest frequency of the grid [Hz]. Default ``None``
                means the Nyquist frequency ``1 / (2 dt)``.
            T (float, optional): Observation time [s]. Default ``4 * YRSID_SI``.
            dt (float, optional): Sampling cadence [s]. Default ``10.0``.
            **kwargs: Forwarded to :meth:`run_wave` (``N``, ``oversample``, ``tdi2``, ...).

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(A, E)``, complex128 host arrays of length
            ``len(arange(0, fmax + df, df))``.

        Raises:
            ValueError: From :meth:`run_wave`, also when the observation, from its start
                time on, is not covered by the orbits.
        """
        if fmax is None:
            fmax = 1 / (2 * dt)
        self.run_wave(*args, T=T, dt=dt, **kwargs)

        out = np.zeros((2, len(np.arange(0.0, fmax + self.df, self.df))), dtype=np.complex128)
        start = int(self.start_inds[0])
        first, last = max(start, 0), min(start + self.N, out.shape[1])
        out[:, first:last] = asnumpy(self.AETf[0, :2])[:, first - start : last - start]
        return out[0], out[1]

    def _apply_parameter_transforms(self, params, parameter_transforms):
        """Apply ``parameter_transforms`` in place to a parameter array (information matrix).

        Args:
            params (xp.ndarray): ``(num_params, num_bin)`` parameters (rows = parameters).
            parameter_transforms (dict): ``{index: fn}`` sets ``params[index] =
                fn(params[index])``; ``{(i, j, ...): fn}`` sets ``params[[i, j, ...]] =
                fn(params[i], params[j], ...)``.

        Returns:
            xp.ndarray: ``params`` (the same array, modified).
        """
        for ind_trans, trans in parameter_transforms.items():
            if isinstance(ind_trans, int):
                params[ind_trans] = trans(params[ind_trans])
            else:
                params[np.asarray(ind_trans)] = trans(*params[np.asarray(ind_trans)])
        return params

    @_noise_was_psd
    def information_matrix(
        self,
        params,
        inverse_psd,
        inds=None,
        eps: float = 1e-9,
        parameter_transforms: Dict = {},
        easy_central_difference: bool = False,
        noise_index=None,
        use_c_implementation: bool = False,
        N = None,
        T: float = 4 * YRSID_SI,
        dt: float = 10.0,
        data_length=None,
        data_splits=None,
        tdi_channel_setup: str = "AE",
        num_per_gpu: Optional[int] = None,
        oversample: int = 1,
        return_cupy: bool = False,
        tdi2: bool = False,
        window: Optional[str] = None,
        window_alpha: float = 0.0,
        batch_size: int = 50000,
        **kwargs
    ):
        r"""Information matrices of a batch of binaries by finite differences.

        The waveform derivatives are 4th-order central differences by default,

        .. math::

            \frac{\partial h}{\partial \lambda_i} \approx
            \frac{-h(\lambda_i + 2\epsilon) + h(\lambda_i - 2\epsilon)
            + 8 [h(\lambda_i + \epsilon) - h(\lambda_i - \epsilon)]}{12 \epsilon},

        or 2nd-order ``[h(+eps) - h(-eps)] / (2 eps)`` with ``easy_central_difference``. The
        matrix is ``Gamma_ij = 4 df Re sum_k conj(dh_i[k]) inverse_psd[k] dh_j[k]`` (per channel for
        ``"AE"`` / ``"AET"``, full channel matrix for ``"XYZ"``), ``df = 1 / T``. Steps are
        taken in the coordinates of ``params``; ``parameter_transforms`` then maps each
        stepped row to the physical basis before generating. All steps of a binary use the same
        frequency bins. Bins without noise do not count.

        Args:
            params (xp.ndarray): ``(num_bin, num_params)`` parameters (rows = binaries; 1D
                is promoted). With no transforms these are the 9 physical parameters, and the extra
                ones of a derived class after them.
            inverse_psd (SensitivityMatrix, xp.ndarray or list): The noise, as in :meth:`get_ll`. An array
                starts at the frequency 0.
            inds (xp.ndarray, optional): Parameter columns to differentiate, in output order.
                Default ``None`` (all).
            eps: Absolute step in every differentiated coordinate. Default ``1e-9``. A step that changes
                the waveform by less than ``1e-4`` of itself is made larger, for each binary, because
                the response has rounding errors of up to about ``1e-7``.
            parameter_transforms: ``{index: fn}`` / ``{(i, j): fn}`` map from ``params`` to the
                physical basis (see :meth:`_apply_parameter_transforms`). Default ``{}``.
            easy_central_difference: Use the 2nd-order rule. Default ``False``.
            noise_index (xp.ndarray, optional): ``(num_bin,)`` noise row of each binary, for arrays.
                Default ``None`` (row 0).
            use_c_implementation: Deprecated, no effect.
            N (int or xp.ndarray, optional): Bins per template; the largest counts for all.
                Default ``None``: automatic, as in :meth:`run_wave`.
            T: Observation time [s], truncated to ``int(T / dt) * dt``. Default ``4 * YRSID_SI``.
            dt: Sampling cadence [s]. Default ``10.0``.
            data_length (int): Bins per noise row; required for a flat array.
            data_splits (xp.ndarray, optional): Device id per noise row, for several ``gpus``.
            tdi_channel_setup: ``"AE"``, ``"AET"`` or ``"XYZ"``. Default ``"AE"``.
            num_per_gpu: Ignored.
            oversample: Multiplier on the automatic ``N``. Default ``1``.
            return_cupy: Return the backend array instead of a host one. Default ``False``.
            tdi2: Second-generation TDI. Default ``False``.
            window: ``"tukey"``, ``"planck"`` or ``None``. Default ``None``.
            window_alpha: Taper parameter; ``0.0`` when ``window`` is ``None``.
            batch_size: Most sources per batch. Default ``50000``; fewer if memory asks for it.
            **kwargs: Ignored.

        Returns:
            np.ndarray: ``(num_bin, len(inds), len(inds))`` float64 matrices, entry
            ``(a, b)`` in ``1 / (unit_a * unit_b)`` (an ``xp`` array with ``return_cupy=True``).

        Raises:
            KeyError: For an unknown ``window`` or ``tdi_channel_setup``.
            ValueError: If the noise does not fit, as in :meth:`get_ll`.
        """
        _no_effect(use_c_implementation)
        self._use_main_device()
        xp, num_samples = self.xp, _num_samples(T, dt)
        T = num_samples * dt
        self.df = 1 / T
        params = xp.atleast_2d(xp.asarray(params))
        self.num_bin, num_params = params.shape
        columns = range(num_params) if inds is None else [int(i) for i in inds]
        noise_index = xp.zeros(self.num_bin, dtype=int) if noise_index is None else xp.asarray(noise_index)
        nchannels = len(tdi_channel_setup)
        weights, _, noise_start = self._noise(inverse_psd, tdi_channel_setup, data_length, T)

        def physical(rows):
            """The 9 parameters of the waveform, and the extra ones."""
            rows = self._apply_parameter_transforms(rows.T.copy(), parameter_transforms or {})
            return self._parameter_rows(rows[:9]), tuple(rows[9:])

        base, args = physical(params)
        N = int((self._default_N(base, args, T, oversample) if N is None else asnumpy(N)).max())
        carrier = xp.rint(base[1] * T).astype(int)

        info_matrix = xp.zeros((self.num_bin, len(columns), len(columns)))
        batch_size = max(1, min(batch_size, 4 * self._points_at_once() // (N * max(1, len(columns)))))
        for start in range(0, self.num_bin, batch_size):
            here = xp.arange(start, min(start + batch_size, self.num_bin))
            dh = xp.zeros((len(here), len(columns), nchannels, N), dtype=complex)

            def template(rows):
                rows, args = physical(rows)
                waves = self._waves(rows, args, N, num_samples, dt, tdi2, window, window_alpha, carrier[here])
                return self._channels(waves[0], tdi_channel_setup)

            def difference(column, step):
                """``h(+step) - h(-step)`` in one parameter."""
                up, down = params[here].copy(), params[here].copy()
                up[:, column] += step
                down[:, column] -= step
                return template(up) - template(down)

            def size_of(x):
                return xp.sqrt((xp.abs(x) ** 2).sum(axis=(1, 2)))

            norm = size_of(template(params[here]))
            for i, column in enumerate(columns):
                step = xp.full(len(here), float(eps))
                near = difference(column, step)
                # The response has rounding errors of up to about 1e-7. A step has to change more.
                change = size_of(near) / (2 * norm)
                small = (change > 0.0) & (change < 1e-4)
                if small.any():
                    step = xp.where(small, step * 1e-3 / xp.where(small, change, 1.0), step)
                    near = difference(column, step)
                if easy_central_difference:
                    dh[:, i] = near / (2.0 * step)[:, None, None]
                else:
                    dh[:, i] = (8.0 * near - difference(column, 2.0 * step)) / (12.0 * step)[:, None, None]
            noise = self._read(weights, noise_index[here], data_splits, carrier[here] - N // 2 - (noise_start or 0), N)
            if noise.ndim == 4:
                weighted = xp.einsum("bcdk,bidk->bick", noise, dh)
            else:
                weighted = noise[:, None] * dh
            info_matrix[here] = 4.0 * self.df * xp.einsum("bick,bjck->bij", dh.conj(), weighted).real

        return info_matrix if return_cupy else asnumpy(info_matrix)


class GBGPU(GBGPUBase):
    """Waveforms and frequency-domain likelihoods for circular galactic binaries.

    The concrete class to instantiate: :class:`GBGPUBase` without extra physics. Methods, attributes and
    parameter conventions are those of :class:`GBGPUBase` and the module docstring. To add
    astrophysics, subclass :class:`GBGPUBase` and implement its hooks (as
    :class:`gbgpu.thirdbody.GBGPUThirdBody` does).

    In the global fit, ``lisatools.globalfit.recipe`` builds one per GB / VGB branch with
    ``GBGPU(force_backend=..., orbits=general_info.gpu_orbits)`` and sets ``gpus``; on the
    WDM path it is a container read by the GB moves. The warm-start match referee
    (``match_referee.build_wave_gen``) builds one on the CPU backend with the run's ICRS
    :class:`~lisatools.detector.L1Orbits` and ``t0`` = the data start, and calls
    :meth:`run_wave`.

    Args:
        orbits: :class:`~lisatools.detector.Orbits` instance (required; ``None`` raises
            ``ValueError``).
        force_backend (str | Backend | tuple, optional): Backend flavor (``"cpu"``,
            ``"cuda13x"``, ``"cuda"``, ...), prefixed with ``gbgpu_``. Default ``None``: a GPU if
            there is one, else the CPU.
        t0 (float, optional): Absolute start time [s] of the observation window. Default
            ``None`` uses ``orbits.sc_t0`` if present, else ``0.0``.
        flip_ref_phase (bool, optional): ``exp(-i phi0)`` instead of ``exp(+i phi0)``. Default
            ``False``.

    Example:
        .. code-block:: python

            import numpy as np
            from lisatools.detector import EqualArmlengthOrbits
            from lisatools.utils.constants import YRSID_SI
            from gbgpu.gbgpu import GBGPU

            gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"),
                       force_backend="cpu")
            amp, f0, fdot, fddot = 2e-23, 2e-3, 7.5e-18, 0.0
            phi0, iota, psi, lam, beta = 0.1, 0.2, 0.3, 0.4, 0.5
            gb.run_wave(amp, f0, fdot, fddot, phi0, iota, psi, lam, beta,
                        T=1.0 * YRSID_SI, dt=10.0)
            X, freqs = gb.X[0], gb.freqs[0]  # (N,) X channel and frequencies [Hz]
    """

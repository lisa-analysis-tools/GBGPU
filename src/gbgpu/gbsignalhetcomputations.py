"""GB signal-heterodyne (sig-het) WDM likelihood: :class:`GBSignalHetComputations`.

This is the production in-model GB likelihood of the global fit. On the WDM path every GB
and VGB in-model repeat proposal is scored here. Everything else (RJ births and removals,
template fills, swaps, scores outside an in-model block) goes to the exact
chunked-heterodyne delegate this object wraps, a :class:`gbgpu.gbcomps.GBWDMComputations`
(a :class:`lisatools.chunked_het.WDMComputationsBase` subclass).

Two construction modes:

* :meth:`GBSignalHetComputations.for_band_engine` (production): a data-less wrapper around
  the chunked delegate, on the delegate's WDM grid, orbits, TDI configuration, ``t_ref``
  and backend (CPU or CUDA). LAT builds it in
  :func:`lisatools.globalfit.stock.erebor.gb.build_sighet_engine` for the GB and VGB
  branches, and the band engine :class:`gbgpu.gb_likelihood.WDMBandLikelihoodEngine`
  drives it. The per-source heterodyne references are built against the buffer's
  residual slabs by :meth:`~GBSignalHetComputations.setup_in_model` (block start and
  mid-block refresh) and released by :meth:`~GBSignalHetComputations.clear_in_model`.
* ``GBSignalHetComputations(data_td, ref_params, ...)``: a CPU-only offline / validation
  object. It transforms time-domain data itself (``lisatools`` ``TDSignal.transform`` and
  ``XYZ2SensitivityMatrix``), builds ONE reference with the backend producer
  ``gb_signal_het_make_reference`` and folds it with :func:`lisatools.signal_het.bin_fold_real`.
  It scores through the v2 in-kernel scorer only.

Scorer selection in :meth:`~GBSignalHetComputations.get_ll` (each knob tested for
non-zero): v5 (``v4_knots`` and ``v5``), else v4 (``v4_knots``), else v3 (``v3_n_nodes``;
a negative value takes its node count from ``_NR_TIERS``), else the v2 in-kernel scorer.
Production runs v5 mode 1 with the carrier-only reference
(``cp_repr="carrier"``), the channel-pair-symmetric ``sym`` carrier fold with the packet
first moment (c1), the compact per-reference stash and the per-reference anchor offset.

With a GB WDM lookup table attached (``for_band_engine(lookup_table=...)``), an internal
:class:`gbgpu.gblookupcomputations.GBLookupComputations` builds the carrier reference
(``SIGHET_REF_BUILD``), scores the anchor (``SIGHET_ANCHOR_ENGINE``) and computes the
information matrix (``SIGHET_INFOMAT_ENGINE``). The sig-het F-stat
(:meth:`~GBSignalHetComputations.setup_fstat_references` /
:meth:`~GBSignalHetComputations.get_fstat_ll_wdm`) scores F-statistic candidates against
shared references (LAT ``FSTAT_USE_SIGHET``, default on).

Parameters are the 9-column physical GB layout ``(amp, f0 [Hz], fdot [Hz/s],
fddot [Hz/s^2], phi0, iota, psi, lam, beta)``; the sky angles are read in the frame of the
delegate's orbits (ICRS right ascension / declination on the global fit, whose orbits are
built with ``frame="icrs"``). The response is the delegate's: its orbits (on the global
fit the unequal-arm ``L1Orbits`` of ``general_info.gpu_orbits``), its TDI configuration
and XYZ channels.

Environment knobs read in this module (default; value on the 9mo / 12mo launchers
``scripts/fstat_proposal/submit_gf_9mo_v9.sh`` and ``scripts/flagship/submit_gf_12mo.sh``):

* ``SIGHET_REF_BUILD``: ``auto`` (default: the lookup table when one is attached), ``fd``
  or ``lookup`` (requires the table). Launchers: ``lookup``.
* ``SIGHET_ANCHOR_ENGINE``: ``chunked`` or ``lookup``; overrides the ``anchor_engine``
  argument when set. Launchers: ``lookup``.
* ``SIGHET_ANCHOR_CORRECT``: ``1`` (default: always), ``0`` (never) or ``auto``. Not set.
* ``SIGHET_INFOMAT_ENGINE``: unset / ``default`` or ``lookup``. Launchers: ``lookup``.
* ``SIGHET_INFOMAT``: the in-model second-difference route of
  :meth:`~GBSignalHetComputations.information_matrix` (default off). Launchers: ``1``,
  inert while ``SIGHET_INFOMAT_ENGINE=lookup``. Its options ``SIGHET_INFOMAT_EPS_SCALE``
  (1.0), ``SIGHET_INFOMAT_ONESIDED`` (off) and ``SIGHET_INFOMAT_VALIDATE`` (off) are not set.
* ``SIGHET_CP_REPR``: ``carrier`` (v5 engines) / ``reim`` (others) by default; ``ampph``
  is the rollback. Not set.
* ``SIGHET_CARRIER_LAYOUT``: ``sym`` (default), ``collapsed`` (equal-arm noise only) or
  ``full``; ``SIGHET_CARRIER_COLLAPSE=0`` is the legacy spelling of ``full``. Not set.
* ``SIGHET_CARRIER_C1``: ``1`` (default) folds the packet first moment. Not set.
* ``SIGHET_FSTAT_CARRIER``: ``1`` (default) carrier reference and sym fold for the
  F-stat. Not set.
* ``GB_SIGHET_FSTAT_MODE``: ``0`` (default, 2 node stages) or ``1`` (4 stages). Not set.
* ``GB_SIGHET_INMODEL_WINDOWED``: unset = compact stash on v5 engines, ``0`` forces the
  full-band stash, any other value requires v5. Launchers: ``1``.
* ``GB_SIGHET_FOLD_MAX_BYTES``: byte budget of the chunked reference build + fold, default
  ``1 << 30`` (read at import). Launchers: ``1073741824``.
* ``GB_SIGHET_WINDOW_MARGIN``: extra layers per side of the carrier window on full-band
  buffers, default 1 (read at import). Not set.
* ``GB_PHASE_MAX_FUSED``: ``1`` (default) uses the fused quadrature in
  ``get_ll(phase_maximize=True)``; ``0`` is the two-call rollback. Launchers: ``1``.
* ``SIGHET_N_CP_SPACING`` (0.35 d; only with an AUTO ``n_cp_build``, e.g. ``-1``),
  ``SIGHET_NT_AUTO_SPACING_H`` (35 h; only with ``nt_layer=-1``) and
  ``SIGHET_SETUP_PROFILE`` (off). Not set.

The :meth:`~GBSignalHetComputations.for_band_engine` arguments come from the LAT
``GBSettings`` / ``VGBSettings`` ``sighet_*`` fields, which read the shared ``SIGHET_*``
names (:func:`lisatools.globalfit.stock.erebor.gb.sighet_engine_kwargs`). The launchers set
``SIGHET_NT_LAYER`` 180 (9mo) / 240 (12mo), ``SIGHET_N_CP=256`` and
``SIGHET_TUKEY_ALPHA=0.01``. The field defaults supply ``SIGHET_V3_NODES=64``,
``SIGHET_V4_KNOTS=128``, ``SIGHET_V4_BAND=16``, ``SIGHET_V5=1``, ``SIGHET_N_SPARSE_FD=1024``
and ``SIGHET_MAX_R=0``.
"""
from __future__ import annotations

import math
import os
import time
from copy import deepcopy

import logging
import numpy as np

logger = logging.getLogger(__name__)
from scipy.signal.windows import tukey as _tukey

from lisatools.domains import TDSettings, TDSignal, WDMSettings
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.sensitivity import XYZ2SensitivityMatrix
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly
from lisatools.signal_het import sparse_time_grid, bin_fold_real

from .parallelbase import GBGPUParallelModule as FastLISAResponseParallelModule


# Peak-memory cap (bytes) for the batched bin-fold in ``setup_in_model``. The
# <h|h> intermediates (Ec + En) dominate the setup's high-water mark, so the
# source axis is chunked to stay under this. 1 GiB leaves room for the
# residual/invC slabs and the reference stash on the same device while still
# batching every realistic block (a mojito-scale source costs ~13 MB here, so
# ~75 sources per chunk).
#
# GB_SIGHET_FOLD_MAX_BYTES overrides it. Lowering it is how the parity gates
# force the multi-chunk branch with only a handful of sources -- otherwise
# concatenation across chunks is never exercised at realistic block sizes.
_SIGHET_FOLD_MAX_BYTES = int(os.environ.get("GB_SIGHET_FOLD_MAX_BYTES", 1 << 30))

# Extra WDM layers each side of the reference carrier included in the WINDOWED
# reference build, beyond the make_reference kernel's own write extent of
# ceil(n_sparse_fd/Nt)+1 layers. The windowed build is EXACT for any margin
# >= 0 (outside the kernel's write window c0 is identically zero, so every
# fold coefficient is too); the default 1 only absorbs the floor-vs-C-integer
# carrier-layer rounding difference between Python and the kernel.
_SIGHET_WINDOW_MARGIN = int(os.environ.get("GB_SIGHET_WINDOW_MARGIN", 1))


def _resolve_n_cp(n_cp_build, Tobs):
    """Control-point count for the spline waveform build.

    ``n_cp_build`` semantics: 0 -> direct per-point evaluation (legacy
    path); > 1 -> explicit count; any other value (negative, or 1) -> AUTO:
    ``ceil(Tobs / SIGHET_N_CP_SPACING) + 1`` nodes (spacing in seconds), clamped
    to [32, 256]. The upper clamp bounds the shared-memory arena (~253 B/node);
    the lower keeps the fit far inside the chunked engine's validated density.
    The 9mo / 12mo runs pass an explicit 256 (``SIGHET_N_CP=256``).

    SPACING DEFAULT 0.35 days (2026-08-19; was 4 days). The 4-day law was
    set by a PHASE criterion (~1e-4 rad spline error of the annual
    Doppler/response modulation) -- sufficient for every per-channel
    quantity, but NOT for the X+Y+Z null-combination coherence of the
    reconstruction: the true GW template cancels in the null direction to
    ~1e-10 of its power, while independent per-channel spline errors at
    4-day spacing leave ~1e-5 there. Under the near-singular low-f XYZ
    inverse covariance (null eigenvalue 54-7500x the differential ones)
    that spurious null power inflated in-model <h|h> by up to ~27x at the
    ANCHOR in the v4 production run (h_h-only corruption: d_h clean at
    0.99-1.06 across all severity classes -- the residual lies in the
    non-null subspace). Measured on the production 3-month grid
    (gb_sighet_bfold_gpu_probe.py, 64 low-f edge-on-heavy sources):
    null-direction excess 3e5x at 32 nodes -> 148x at 256; scored anchor
    hh max ``|log ratio|`` 0.31 -> 1.5e-4; setup cost +2.6%. At 3 months AUTO
    now resolves to the 256 ceiling. NOTE for Tobs >~ 6 months the ceiling
    caps the density below this criterion again (23-month: 2.7-day
    effective spacing) -- longer runs need the arena raised or the
    B moments built from the exact task-b fill (see
    project_signal_het_amp_phase_redesign).

    Args:
        n_cp_build (int): Requested count (see above).
        Tobs (float): Observation time [s], used only by AUTO.

    Returns:
        int: The resolved node count (0 for the direct path).
    """
    if n_cp_build == 0:
        return 0
    if n_cp_build > 1:
        return int(n_cp_build)
    spacing = float(os.environ.get("SIGHET_N_CP_SPACING", 0.35 * 86400.0))
    return int(np.clip(int(math.ceil(float(Tobs) / spacing)) + 1, 32, 256))


#: Control-point representation of the spline waveform build
#: (``gbfd_build_one_source``: the make_reference stash and the v2 candidate
#: build). ``"ampph"``: cubic splines of each XYZ channel's signed amplitude
#: and phase. ``"reim"``: cubic splines of the Re and Im parts of each
#: channel's envelope demodulated by the common reference phase -- identical
#: at the nodes, LINEAR in the channel values between them, so the low-f
#: X+Y+Z null is interpolated as itself. Per-channel amp/phase splines break
#: that null where an envelope passes near zero (edge-on / pattern-null
#: sources: the phase swings steeply and differently per channel) and the
#: near-singular low-f XYZ invC amplifies the leak. Measured on the 6-month
#: production grid (compiled v5, 256 nodes, SNR 100): edge-on anchor offsets
#: up to 0.1 lnL from the amp/phase build vs <= 7e-5 for the exact direct
#: build. The same knob switches the v5 scorer's candidate NODE-RATIO fit
#: from log-polar (dlnA, dphi) cubics to Re/Im cubics of the derotated
#: complex ratio: the log-polar fit exp()-amplifies spline overshoot near
#: envelope minima and flip spans (compiled 6-month check: eps up to 1e7 x
#: the true dlnL on edge-on / pattern-null sources at posterior-scale steps).
#: v2/v3/v4 keep their log-polar fits. Env SIGHET_CP_REPR (default "carrier" on v5
#: engines, "reim" elsewhere; "reim" / "ampph" are the rollbacks).
_CP_REPRS = ("ampph", "reim", "carrier")
#: ``"carrier"`` = ``"reim"`` with a CARRIER-ONLY in-model reference (v5 only): the stash is
#: built with a unit envelope in every channel (the reference's common phase only) and the v5
#: node "ratio" is each channel's own demodulated envelope -- no division by a per-channel
#: reference envelope, so the node fit is linear in the channels and the low-f X+Y+Z null
#: survives. (The Re/Im node ratio still divides channel by channel: its error was measured to
#: sit ~100 % in the T = X+Y+Z direction, which the near-singular low-f XYZ invC amplifies.)
#: F-stat references and v2 candidate builds use the plain Re/Im code.
_SIGHET_CARRIER = 1048576     # == GB_SIGHET_CARRIER in gb_tdi_on_the_fly.cu


def _resolve_cp_repr(cp_repr):
    """Resolve the control-point representation (one of ``_CP_REPRS``).

    Args:
        cp_repr (str or None): ``"ampph"``, ``"reim"`` or ``"carrier"`` (case-insensitive);
            ``None`` reads ``SIGHET_CP_REPR`` (default ``"carrier"``).

    Returns:
        str: The lower-cased representation.

    Raises:
        ValueError: For any other value.
    """
    if cp_repr is None:
        cp_repr = os.environ.get("SIGHET_CP_REPR", "carrier")
    cp_repr = str(cp_repr).lower()
    if cp_repr not in _CP_REPRS:
        raise ValueError(f"cp_repr must be one of {_CP_REPRS}, got {cp_repr!r}")
    return cp_repr


def _n_cp_kernel_arg(g, allow_carrier=False):
    """The ``n_cp_sig`` the kernels take: the node count, NEGATED for the
    Re/Im representation, ``-(n + _SIGHET_CARRIER)`` for a carrier-only
    reference build (only where ``allow_carrier``: the v5 in-model stash)
    -- ``gbfd_build_one_source`` decodes it; the direct path, ``0``, has no
    representation."""
    n = int(g["n_cp_build"])
    rep = g.get("cp_repr", "ampph")
    if n <= 1 or rep == "ampph":
        return n
    if rep == "carrier" and allow_carrier:
        return -(n + _SIGHET_CARRIER)
    return -n


#: v5_mode bit: the stash is the carrier-mode COLLAPSED layout (moments
#: (n, 3 [q], W, Ns) in B0/B1/B0nc/B1nc; see _collapsed_carrier_fold).
_V5_COLLAPSED = 4
#: v5_mode bit: the carrier SYM layout (per channel-pair moments, B0/B0nc the
#: diagonal pairs, B1/B1nc the off-diagonal ones, each (n, 3 [q], 3, W, Ns)).
_V5_SYM = 8
#: sig-het F-stat fstat_mode bits: carrier reference (Re/Im filter ratio) and the
#: SYM Gram fold (GB_SIGHET_FSTAT_CARRIER / GB_SIGHET_FSTAT_SYM in the kernel).
_FSTAT_CARRIER = 4
_FSTAT_SYM = 8


def _invc_channel_symmetric(invC, xp, rtol=1e-12):
    """True if every pixel's XYZ inverse covariance has the form a*I + b*J (equal
    diagonals, equal off-diagonals) to ``rtol`` -- the equal-arm noise model's
    structure, which lets the carrier-mode stash collapse its channel-pair axes.
    ``invC`` (..., 3, 3, W, Nt)."""
    iC = xp.real(invC)
    if iC.size == 0:
        return True
    d0, o0 = iC[..., 0, 0, :, :], iC[..., 0, 1, :, :]
    scale = float(xp.abs(d0).max())
    tol = rtol * scale
    # one (c, d) plane at a time: no temporary larger than a ninth of invC
    for c, d in ((1, 1), (2, 2)):
        if float(xp.abs(iC[..., c, d, :, :] - d0).max()) > tol:
            return False
    for c, d in ((0, 2), (1, 2), (1, 0), (2, 0), (2, 1)):
        if float(xp.abs(iC[..., c, d, :, :] - o0).max()) > tol:
            return False
    return True


def _window_dj(window, xp):
    """``dW/dj`` of the WDM analysis window on its own index grid (4th-order central
    difference; the window is zero at both ends, and its transition band spans ~Nt/4
    points, so the truncation error is ~1e-12 relative)."""
    w = np.asarray(window.get() if hasattr(window, "get") else window, dtype=np.float64)
    p = np.concatenate([np.zeros(2), w, np.zeros(2)])
    return xp.asarray((-p[4:] + 8.0 * p[3:-1] - 8.0 * p[1:-3] + p[:-4]) / 12.0)


def _c1_scale(Nt):
    """make_reference(window = dW/dj) times this is the packet FIRST MOMENT
    c1(m, n) = sum_t (t - t_n) / layer_dt * psi_mn(t) z(t): FT[(t - t_n) p_mn] =
    (i / 2 pi) G'(f - f_m) e^{-2 pi i (f - f_m) t_n}, dG/df = Nt layer_dt dW/dj."""
    return -1j * float(Nt) / (2.0 * np.pi)


def _invc_pair_symmetric(invC, xp, rtol=1e-12):
    """True if every pixel's XYZ inverse covariance is symmetric in its channel pair
    (``iC_cd == iC_dc``) to ``rtol`` -- what the carrier SYM layout needs (any noise
    model, unequal arms included). ``invC`` (..., 3, 3, W, Nt)."""
    iC = xp.real(invC)
    if iC.size == 0:
        return True
    tol = rtol * float(xp.abs(iC[..., 0, 0, :, :]).max())
    for c, d in ((0, 1), (0, 2), (1, 2)):
        if float(xp.abs(iC[..., c, d, :, :] - iC[..., d, c, :, :]).max()) > tol:
            return False
    return True


#: channel pairs of the carrier SYM layout: the diagonal block goes to B0 / B0nc,
#: the off-diagonal one to B1 / B1nc (kernel order).
_SYM_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _collapsed_carrier_fold(res, c0_dense, invC, n_b_idx_local, stride, Nt_active,
                            c1_dense=None, layout="collapsed"):
    """Carrier-mode bin fold with the channel-pair axes COLLAPSED, plus the second moment.

    In carrier mode c0 is the same in every channel, and the equal-arm XYZ inverse
    covariance is ``iC_cd = a delta_cd + b`` (checked by the caller), so every
    ``sum_bin conj(c0) iC_cd c0 n_off^q`` is ``a_q delta_cd + b_q``: the stash keeps
    ``(a_q, b_q)`` for q = 0, 1, 2 (conj and non-conj) instead of nch^2 blocks, and the
    fold becomes ``a_q sum_c X_cc + b_q sum_cd X_cd``. The q = 2 moment multiplies
    ``conj(dr) dr`` -- the term that makes the fold's ``<h|h>`` exact for its own
    piecewise-linear r. It was dropped from the full layout (harmless while r ~ 1 near
    the reference; a first-order anchor error once r is the whole envelope).

    ``c1_dense`` (the packet first moment, see ``_c1_scale``): the template becomes
    ``c0 (r + dr n_off) + c1 dr`` -- the envelope's slope ACROSS each wavelet's time
    support, which the carrier-only reference otherwise drops (largest mid-transition
    of the Meyer window, zero on its flat top). It folds into the same moments: A1
    gains ``S(Dre c1)``; the q = 1 conj moments gain ``F0 = sum conj(c0) c1 n^0``
    (complex -- the kernel pairs them with ``2 sum conj(r) dr``, which equals the
    symmetric pair whenever the moment is real); q = 2 gains ``2 Re F1 + sum |c1|^2``;
    the non-conj q = 1 / q = 2 gain ``sum c0 c1`` / ``2 sum c0 c1 n + sum c1^2``.

    ``layout="collapsed"`` returns ``(A0p, A1p, Pa, Pb, Pna, Pnb)``: A0p / A1p
    ``(k, nch, W, Ns)`` exactly as ``bin_fold_real`` (plus the c1 term); the moments
    ``(k, 3, W, Ns)`` indexed by q -- ``Pa = sum |c0|^2 a n^q``, ``Pb = sum |c0|^2 b n^q``,
    ``Pna = sum c0^2 a n^q``, ``Pnb = sum c0^2 b n^q`` (plus the c1 terms).

    ``layout="sym"`` drops the equal-arm assumption: any channel-SYMMETRIC inverse
    covariance (unequal arms included). The same moments are kept per unique channel
    pair ``_SYM_PAIRS`` instead of per (a, b): ``(A0p, A1p, B0, B1, B0nc, B1nc)`` with
    the conj / non-conj moments ``(k, 3 [q], 3 [pair], W, Ns)`` -- B0 / B0nc the
    diagonal pairs, B1 / B1nc the off-diagonal ones (the full layout's array sizes)."""
    from lisatools.utils.utility import get_array_module

    xp = get_array_module(c0_dense)
    N_sparse_t = len(n_b_idx_local)
    bin_edges = np.arange(N_sparse_t + 1) * stride
    bin_edges[-1] = Nt_active
    bin_idx = np.repeat(np.arange(N_sparse_t), np.diff(bin_edges).astype(int))
    nb_loc = np.asarray(n_b_idx_local.get() if hasattr(n_b_idx_local, "get")
                        else n_b_idx_local)
    n_off = (np.arange(Nt_active) - nb_loc[bin_idx]).astype(float)
    # The bins are contiguous runs of ``stride`` pixels (the last one runs to
    # Nt_active), so "sum over each bin of x n_off^q" is a reshape-sum: O(Nt). It
    # used to be a dense (Nt, Ns) indicator matmul, O(Nt Ns) -- quadratic in the span
    # (CPU, 16 refs: 103 ms / ref at 180 d, 1269 ms at 720 d) and the dominant setup
    # cost once the reference comes from the lookup table.
    head = (N_sparse_t - 1) * stride
    if head > Nt_active:
        raise ValueError(f"sparse grid ({N_sparse_t} bins of {stride}) overruns "
                         f"Nt_active={Nt_active}")
    nq = (None, xp.asarray(n_off), xp.asarray(n_off ** 2))

    def S(x, q=0):
        if q:
            x = x * nq[q]
        out = xp.empty(x.shape[:-1] + (N_sparse_t,), dtype=x.dtype)
        out[..., :-1] = x[..., :head].reshape(x.shape[:-1] + (N_sparse_t - 1, stride)).sum(-1)
        out[..., -1] = x[..., head:].sum(-1)
        return out

    iC = xp.real(xp.asarray(invC))
    Dre = xp.einsum("kcmn,kcdmn->kdmn", xp.real(xp.asarray(res)), iC)
    c0_all = xp.asarray(c0_dense)
    c0 = c0_all[:, 0]                                     # (k, W, Nt): the carrier
    if c0_all.size and float(xp.abs(c0_all - c0[:, None]).max()) > (
            1e-12 * float(xp.abs(c0).max())):
        raise RuntimeError(
            "collapsed sig-het fold: the reference c0 differs across channels "
            "(the carrier-only reference must be channel-independent).")
    u, w = xp.real(c0)[:, None], xp.imag(c0)[:, None]
    A0p = 2.0 * (S(Dre * u) + 1j * S(Dre * w))
    A1p = 2.0 * (S(Dre * u, 1) + 1j * S(Dre * w, 1))
    if layout == "collapsed":
        b_ = iC[:, 0, 1]
        weights = (iC[:, 0, 0] - b_, b_)
    elif layout == "sym":
        weights = tuple(iC[:, c, d] for c, d in _SYM_PAIRS)
    else:
        raise ValueError(f"unknown carrier fold layout {layout!r}")
    E = xp.abs(c0) ** 2
    En = c0 * c0

    def mom(x):
        return xp.stack([S(x, q).astype(xp.complex128) for q in range(3)], axis=1)

    Pc = [mom(E * wgt) for wgt in weights]       # conj moments per weight
    Pn = [mom(En * wgt) for wgt in weights]      # non-conj
    if c1_dense is not None:
        c1 = xp.asarray(c1_dense)[:, 0]
        A1p = A1p + 2.0 * S(Dre * c1[:, None])
        F = xp.conj(c0) * c1
        K = xp.abs(c1) ** 2
        G = c0 * c1
        L = c1 * c1
        for P, wgt in zip(Pc, weights):
            P[:, 1] += S(F * wgt)
            P[:, 2] += 2.0 * xp.real(S(F * wgt, 1)) + S(K * wgt)
        for P, wgt in zip(Pn, weights):
            P[:, 1] += S(G * wgt)
            P[:, 2] += 2.0 * S(G * wgt, 1) + S(L * wgt)
    if layout == "collapsed":
        return (A0p, A1p, xp.ascontiguousarray(Pc[0]), xp.ascontiguousarray(Pc[1]),
                xp.ascontiguousarray(Pn[0]), xp.ascontiguousarray(Pn[1]))
    blk = lambda P: xp.ascontiguousarray(xp.stack(P, axis=2))   # (k, 3 q, 3 pair, W, Ns)
    return A0p, A1p, blk(Pc[:3]), blk(Pc[3:]), blk(Pn[:3]), blk(Pn[3:])


def _v5_nodes_arg(g, nodes):
    """The v5 node-count argument: log-polar (``ampph``), Re/Im (``reim``,
    negated) or Re/Im against the carrier-only reference (``carrier``)."""
    rep = g.get("cp_repr", "ampph")
    nodes = int(nodes)
    if rep == "carrier":
        return -(nodes + _SIGHET_CARRIER)
    return -nodes if rep == "reim" else nodes


def _c0_row_mask_bits(c0, xp):
    """Bit-packed ``|c0|`` row-floor mask -- the v5 scorer's only view of c0.

    ``c0`` is the reference stash, ``(n, nch, L, N_sparse_t)`` -- ``L`` is
    ``Nf_active`` on the full-band layout and the compact window width
    ``W_slab`` on the windowed one. Returns ``uint64`` of shape
    ``(n, nch, L, ceil(N_sparse_t / 64))`` with bit ``b % 64`` of word
    ``b // 64`` set where pixel ``b`` survives its row's floor. The floor
    is a per-row reduction, so the compact mask is bit-for-bit the window
    rows of the full-band one (the rows it omits held all-zero c0, hence
    all-clear bits).

    This is EXACTLY the test the v4 kernel runs -- ``|c0| > max(1e-12 *
    max_b |c0|, 1e-300)`` along each ``(c, m_local)`` row -- hoisted out of
    the scorer. It depends only on the reference, never on the candidate
    being scored, yet v4 recomputes it (and re-reads all of c0 twice, on
    nch*M of 128 threads) inside every candidate's block. Doing it once here
    is what lets the v5 fold rebuild ``r``/``dr`` from ``r_pix`` and one bit
    instead of from a materialised 480 B/pixel shared scratch. See the V5
    section of ``cutils/gb_tdi_on_the_fly.cu``.

    ``max`` is exact and order-independent, and the comparison is the same
    comparison, so the mask is bit-for-bit v4's -- which is what makes the
    v5 fold bit-identical rather than merely equal to round-off.
    """
    mag = xp.abs(c0)
    floor_a = 1e-12 * mag.max(axis=-1)
    floor_th = xp.where(floor_a > 1e-300, floor_a, 1e-300)
    keep = mag > floor_th[..., None]
    N = keep.shape[-1]
    nwords = (N + 63) // 64
    pad = nwords * 64 - N
    if pad:
        keep = xp.concatenate(
            [keep, xp.zeros(keep.shape[:-1] + (pad,), dtype=bool)], axis=-1)
    k = keep.reshape(keep.shape[:-1] + (nwords, 64)).astype(xp.uint64)
    # Disjoint bits, so the sum IS the bitwise or -- and it vectorises.
    bits = xp.arange(64, dtype=xp.uint64)
    return xp.ascontiguousarray((k << bits).sum(axis=-1, dtype=xp.uint64))


def _recommended_edge_cut(Nt, tukey_alpha, margin=8):
    """Edge-cut (WDM time-layers) matching the Tukey taper: ``max(20, taper+margin)``,
    where the taper is ``ceil(0.5*alpha*Nt)`` layers. Auto-decided from the window."""
    taper = int(math.ceil(0.5 * float(tukey_alpha) * int(Nt)))
    return max(20, taper + int(margin))


#: Bytes held back from the device shared-memory limit in the PYTHON budget
#: checks below, covering the kernels' STATIC shared usage (cub reduce
#: scratch, link tables -- ~100-200 B measured from source) that only the
#: C++ side can query exactly (``cudaFuncGetAttributes``). The C++ wraps
#: re-check with the exact static size before every launch, so this reserve
#: only has to be conservative, not exact.
_SIGHET_STATIC_SHARED_RESERVE = 2048

#: Fused phase-max sign contract. The scorers accumulate a complex sum whose
#: real part is 2<d|h>; a physical phi0 shift is a unit phasor on every
#: candidate-linear term, so Im of that sum is +/- the SAME inner product at
#: phi0 + pi/2. This constant normalizes the raw kernel Im to EXACTLY
#: "d_h at phi0 + pi/2" (one constant for the whole family: v2/v3/v4/v5 all
#: build the same heterodyne ratio r, validated against each other, so they
#: share the phasor direction). Pinned EMPIRICALLY by the signed stash-parity
#: asserts in tests/test_phase_max_fused.py -- |D| is sign-blind, so never
#: "derive" this analytically; flip it only if that test says so.
_QUAD_SIGN_SIGHET = +1.0


def _al16(x):
    """16-byte alignment helper -- mirror of ``GB_SIGHET_V5_AL``."""
    return (int(x) + 15) & ~15


def _sighet_fstat_shared_bytes(n_nodes, n_knots, nchannels, m_half,
                               N_sparse_t, band_len, n_stages):
    """EXACT mirror of ``gb_sighet_fstat_shared_bytes`` + the underlying
    ``gb_sighet_v5_region_sizes`` (cutils/gb_tdi_on_the_fly.cu).

    KEEP IN LOCKSTEP WITH THE C++ -- integer arithmetic only, region for
    region (N_PARAMS_MAX = 20 there; cmplx = 16 B; the fstat carve is the v5
    flat carve with region G re-sized for ``n_stages`` r_pix slabs plus the
    shared mask rows). The C++ wrap re-validates with the same formula (plus
    the exact static-shared size) before the launch, so a drift here cannot
    corrupt a launch -- it can only mis-predict the setup-time clamp, and
    ``tests/test_sighet_shared_budget.py`` pins this mirror to reference
    values computed from the C++ source.
    """
    M = 2 * int(m_half) + 1
    nwords = (int(N_sparse_t) + 63) // 64
    n_fit = (int(n_nodes) if band_len > 0
             else max(int(n_knots), int(n_nodes)))
    szA = _al16(2 * 20 * 8)                                   # N_PARAMS_MAX
    szB = _al16(n_nodes * 8)
    szC = _al16(8 * nchannels * n_nodes * 8)
    szBk = _al16(n_knots * 8)
    szD = _al16(9 * n_fit * 8)
    szE = _al16(2 * nchannels * n_nodes * 16 + 6 * n_nodes * 8
                + n_nodes * 4 + n_nodes * 1)
    szF = _al16(2 * nchannels * n_knots * 8)
    szCI = 0 if band_len > 0 else _al16(6 * nchannels * n_knots * 8)
    szG = _al16(n_stages * 2 * nchannels * N_sparse_t * 8
                + nchannels * M * nwords * 8)
    return szA + szB + szC + szBk + szD + szE + szF + szCI + szG


def _resolve_nt_layer(nt_layer, Nf, Nt, Nt_active, dt, *, v3_n_nodes,
                      v4_knots, v4_band, m_half, device_shared_limit):
    """Resolve the ``nt_layer`` knob for ``for_band_engine``.

    * explicit ``nt_layer > 0``: snapped to the nearest divisor of ``Nt``
      (ties -> the larger, i.e. denser/more accurate, side) -- the
      pre-existing behavior, unchanged. Never device-clamped: an explicit
      accuracy prescription that cannot fit must FAIL LOUDLY downstream
      (``_check_fstat_shared_for_device`` / the C++ wrap guards), not be
      quietly degraded.
    * ``nt_layer == -1``: AUTO. Derive from Tobs targeting a CONSTANT
      sparse-time spacing (~35 h; env ``SIGHET_NT_AUTO_SPACING_H``) -- the
      accuracy studies' constant-temporal-density finding: the 2/4-yr
      accuracy "wall" was the coarse sparse TIME grid, and N_sparse_t ~ 510
      at 2 yr (~34.5 h spacing) passes the full tiered battery, matching
      the 23-month prescription (525 -> 32 h). Snapped to a divisor of Nt,
      then CLAMPED to the largest divisor whose fstat-scorer shared budget
      (production ``fstat_mode=0``) fits ``device_shared_limit`` (pass
      ``None`` on CPU -- no clamp). The knob DEFAULT stays 64; auto is
      opt-in via ``SIGHET_NT_LAYER=-1``. The 9mo / 12mo launchers pass explicit
      values (180 / 240).

    The sparse time grid then has ``N_sparse_t = Nt_active // (Nt // nt_layer)``
    points (:func:`lisatools.signal_het.sparse_time_grid`).

    Returns:
        int: A divisor of ``Nt``.

    Raises:
        ValueError: ``nt_layer`` is 0 or negative other than -1, or AUTO finds no
            divisor of ``Nt`` that fits ``device_shared_limit``.
    """
    nt_layer = int(nt_layer)
    auto = nt_layer == -1
    if auto:
        spacing_h = float(os.environ.get("SIGHET_NT_AUTO_SPACING_H", "35.0"))
        layer_dt = float(Nf) * float(dt)
        stride_t = max(1, int(round(spacing_h * 3600.0 / layer_dt)))
        nt_layer = max(2, int(Nt) // stride_t)
        logger.info(
            "sig-het nt_layer AUTO: target spacing %.1f h -> stride %d "
            "layers -> nt_layer %d (Nt=%d, layer_dt=%.0f s).",
            spacing_h, stride_t, nt_layer, Nt, layer_dt)
    elif nt_layer <= 0:
        raise ValueError(
            f"sig-het nt_layer={nt_layer} invalid; pass a positive layer "
            "count or -1 for AUTO.")
    if Nt % nt_layer != 0:
        divisors = [d for d in range(2, Nt + 1) if Nt % d == 0]
        snapped = min(divisors, key=lambda d: (abs(d - nt_layer), -d))
        logger.warning(
            "sig-het nt_layer=%d does not divide Nt=%d; snapping to %d "
            "(stride %d).", nt_layer, Nt, snapped, Nt // snapped)
        nt_layer = snapped
    if auto and device_shared_limit:
        budget = int(device_shared_limit) - _SIGHET_STATIC_SHARED_RESERVE
        _nn = int(v3_n_nodes) if int(v3_n_nodes) > 0 else 64
        _band = 2 * int(v4_band)

        def _fits(layer):
            nsp = int(Nt_active) // (int(Nt) // layer)
            return _sighet_fstat_shared_bytes(
                _nn, int(v4_knots), 3, int(m_half), nsp, _band, 2) <= budget

        if not _fits(nt_layer):
            fitting = [d for d in range(2, nt_layer)
                       if Nt % d == 0 and _fits(d)]
            if not fitting:
                raise ValueError(
                    f"sig-het nt_layer AUTO: no divisor of Nt={Nt} fits "
                    f"this device's {int(device_shared_limit)} B "
                    "shared-memory limit for the fstat scorer.")
            logger.warning(
                "sig-het nt_layer AUTO: %d exceeds the device fstat shared "
                "budget; clamped to %d.", nt_layer, fitting[-1])
            nt_layer = fitting[-1]
    return nt_layer


class GBSignalHetComputations(FastLISAResponseParallelModule):
    """Signal-heterodyne GB likelihood on a WDM grid.

    Each candidate is scored against a fixed heterodyne reference. The reference's complex
    WDM coefficients ``c0`` (at the sparse time pixels of
    :func:`lisatools.signal_het.sparse_time_grid`) are folded once with the data and the
    inverse covariance into per-reference moments (``A0`` / ``A1`` for ``<d|h>``, ``B0`` /
    ``B1`` / ``B0nc`` / ``B1nc`` for ``<h|h>``). A candidate then enters only through a
    smooth ratio ``r`` to the reference (and its slope ``dr``), fitted from a few spline
    nodes inside one fused kernel call. The returned value is
    ``-0.5 * d_d + <d|h> - 0.5 * <h|h>`` (real projection, XYZ channels).

    There are two ways to build one:

    * :meth:`for_band_engine` (the production path, CPU or CUDA): a data-less wrapper
      around a chunked-heterodyne :class:`gbgpu.gbcomps.GBWDMComputations`. References
      are built per block by :meth:`setup_in_model`; :meth:`get_ll_wdm` scores through
      the sig-het kernel while a reference is active and through the delegate otherwise.
    * The constructor below (CPU only, offline / validation): loads time-domain data,
      builds ONE reference from ``ref_params`` and scores with the v2 in-kernel scorer
      through :meth:`get_ll`. It has no chunked delegate, so the band-engine methods
      (:meth:`get_ll_wdm`, :meth:`fill_global_wdm`, ...) are not available on it.

    Args:
        data_td (np.ndarray): XYZ time-domain data, ``(3, Nf * Nt)``, sampled every ``dt``
            from ``t0``. It is multiplied by a Tukey window of ``tukey_alpha`` before the
            WDM transform.
        ref_params (array-like): The heterodyne reference, 9 physical GB parameters
            ``(amp, f0, fdot, fddot, phi0, iota, psi, lam, beta)``.
        Nf (int): WDM frequency layers.
        Nt (int): WDM time pixels.
        dt (float): Sampling cadence [s].
        t0 (float): Start time of the data [s].
        t_ref (float): GB phase reference time [s] of the response generator.
        orbits (Orbits): Orbits for :class:`lisatools.response.tdionfly.GBTDIonTheFly`;
            the sky angles are read in their frame.
        tdi_config (TDIConfig or str): TDI configuration; a string is built into a
            :class:`lisatools.response.tdiconfig.TDIConfig`.
        min_freq (float): Lower edge of the WDM active band [Hz].
        max_freq (float): Upper edge of the WDM active band [Hz].
        sens_model (str, optional): Noise model of
            :class:`lisatools.sensitivity.XYZ2SensitivityMatrix`. Default ``"scirdv1"``.
        edge_cut (int, optional): WDM time layers cropped from each end of the active
            region. Default ``None``: ``max(20, ceil(0.5 * tukey_alpha * Nt) + 8)``.
        nt_layer (int, optional): Sparse time-grid size; must divide ``Nt`` (not snapped
            here, unlike :meth:`for_band_engine`). Default ``64``.
        n_sparse_fd (int, optional): FD samples of the reference build. Default ``1024``.
        m_active_half_width (int, optional): Active layers each side of a candidate's
            carrier layer (2 -> 5 layers). Default ``2``.
        max_r (float, optional): Heterodyne-ratio magnitude clip of the v2 kernel; 0 = off.
            Default ``0.0``.
        tukey_alpha (float, optional): Tukey alpha as a fraction of the whole observation,
            for the data window and the reference build. Default ``0.05``.
        n_cp_build (int, optional): Spline control points of the reference build; 0 =
            direct evaluation, > 1 = explicit, otherwise AUTO (``_resolve_n_cp``).
            Default ``-1``.
        cp_repr (str, optional): Control-point representation (``_CP_REPRS``); ``None``
            reads ``SIGHET_CP_REPR``. On this path ``"carrier"`` builds like ``"reim"``.
            Default ``None``.
        force_backend (str, optional): ``"cpu"``. Default ``"cpu"``. The guard also lets
            ``"gbgpu_cpu"`` through, but that string is then handed to the lisatools
            frontends (``TDSettings``, ``WDMSettings``, ...), which prefix it again to the
            unregistered ``"lisatools_gbgpu_cpu"`` and raise ``ValueError``. Pass it
            explicitly: ``None`` resolves the bare flavor names of
            :meth:`supported_backends` to a ``gbt_*`` backend, which has no
            ``GBComputationGroupWrap``.

    Raises:
        NotImplementedError: ``force_backend`` is any other string (the constructor is
            CPU-only; use :meth:`for_band_engine` for CUDA).

    Attributes:
        cpp: The backend's ``GBComputationGroupWrap`` (the sig-het kernels).
        tdi_wrap: The C++ response wrap (``GBTDIonTheFly.wave_gen``) the kernels read.
        chunked (GBWDMComputations): The chunked delegate (:meth:`for_band_engine` only).
        d_d (float): Constant of the returned ln L: ``<d|d>`` of the loaded data on the
            constructor path; the delegate's ``d_d`` (0 on the global fit) on the
            :meth:`for_band_engine` path.
        m_half (int): ``m_active_half_width``.
        window_full (xp.ndarray): The WDM analysis window, ``(Nt,)``.
        n_sparse_local (xp.ndarray): Sparse time pixels (active-local), ``(N_sparse_t,)``.
        params_ref_all (xp.ndarray): Reference parameters of the stash, ``(n_ref, 9)``;
            ``None`` when no stash is held.
        c0_sparse_all, A0_all, A1_all, B0_all, B1_all, B0nc_all, B1nc_all: The coefficient
            stash, one row per reference (layout set by :meth:`setup_in_model`).
        c0_mask_all (xp.ndarray): The v5 bit-packed ``|c0|`` row-floor mask.
        d_h_out, h_h_out, d_h_im_out: ``<d|h>``, ``<h|h>`` and the phi0 + pi/2 quadrature
            of the last :meth:`get_ll_wdm` call, ``(N,)``.
        last_d_h, last_h_h, last_d_h_im: The same for the last :meth:`get_ll` call.
        phase_angle: Maximising phi0 shift of ``get_ll(phase_maximize=True)``, else
            ``None``.
        N_arr, M_mat: The last F-stat outputs of :meth:`get_fstat_ll_wdm`.
        analysis (AnalysisContainer): The loaded data and sensitivity (constructor only).

    Example:
        .. code-block:: python

            from lisatools.detector import ESAOrbits
            from lisatools.domains import WDMSettings
            from gbgpu.gbcomps import GBWDMComputations
            from gbgpu.gbsignalhetcomputations import GBSignalHetComputations

            wdm = WDMSettings(256, 512, 10.0, t0=t_start, min_freq=1e-4, max_freq=2e-2,
                              min_time=40 * 256 * 10.0, max_time=472 * 256 * 10.0,
                              force_backend="cpu")
            chunked = GBWDMComputations(wdm, t_ref=t_start, Nt_sub=128, n_pad=16,
                                        N_sparse=256, orbits=ESAOrbits(force_backend="cpu"),
                                        tdi_config="2nd generation", force_backend="cpu",
                                        tdi_type="XYZ")
            # the production v5 knobs (nt_layer is 180 / 240 on the 9mo / 12mo grids)
            sighet = GBSignalHetComputations.for_band_engine(
                chunked, nt_layer=64, tukey_alpha=0.01, n_cp_build=256,
                v3_n_nodes=64, v4_knots=128, v4_band=16, v5=1)

            # holder: exposes linear_data_arr[0] / linear_psd_arr[0] (one slab per slot)
            sighet.setup_in_model(holder, params_ref, slots)   # params_ref: (n, 9)
            ll = sighet.get_ll_wdm(params, holder, data_index=slots)
            sighet.clear_in_model()                             # back to the delegate
    """

    @classmethod
    def supported_backends(cls):
        """Backend flavors in preference order (bare names, no ``gbgpu_`` prefix).

        Only used when ``force_backend=None``, which then resolves to a ``gbt_*`` backend
        (see the class docstring); pass an explicit flavor instead.

        Returns:
            list[str]: ``["cpu", "cuda11x", "cuda12x", "cuda13x"]``.
        """
        return ["cpu", "cuda11x", "cuda12x", "cuda13x"]

    def __init__(self, data_td, ref_params, *, Nf, Nt, dt, t0, t_ref,
                 orbits, tdi_config, min_freq, max_freq, sens_model="scirdv1",
                 edge_cut=None, nt_layer=64, n_sparse_fd=1024, m_active_half_width=2,
                 max_r=0.0, tukey_alpha=0.05, n_cp_build=-1, cp_repr=None,
                 force_backend="cpu"):
        if isinstance(force_backend, str) and force_backend not in ("cpu", "gbgpu_cpu"):
            raise NotImplementedError(
                "GBSignalHetComputations' full data-loading constructor is the "
                "CPU offline/validation path (numpy TDSignal transforms). For "
                "GPU in-model scoring use for_band_engine(), which inherits "
                "the chunked delegate's backend.")
        super().__init__(force_backend=force_backend)
        self.cpp = self.backend.GBComputationGroupWrap()

        self.taper_layers = int(math.ceil(0.5 * float(tukey_alpha) * int(Nt)))
        self.edge_cut = int(_recommended_edge_cut(Nt, tukey_alpha)
                            if edge_cut is None else edge_cut)
        self.m_half = int(m_active_half_width)

        Nobs = Nf * Nt
        Tobs = Nt * Nf * dt
        self.n_cp_build = _resolve_n_cp(n_cp_build, Tobs)
        self.cp_repr = _resolve_cp_repr(cp_repr)
        t_arr = np.arange(Nobs) * dt + t0
        # plain backend flavor for the lisatools frontends (TDIConfig / TDSettings /
        # WDMSettings / GBTDIonTheFly). self.backend is the GBGPU COMPOSITE backend
        # (name "gbgpu_cpu") whose GBComputationGroupWrap self.cpp uses; the
        # lisatools objects want the plain flavor ("cpu").
        bname = force_backend if isinstance(force_backend, str) else "cpu"
        if isinstance(tdi_config, str):
            tdi_config = TDIConfig(tdi_config, force_backend=bname)
        td_set = TDSettings(Nobs, dt, t0=t0, force_backend=bname)
        window = (_tukey(Nobs, alpha=tukey_alpha).astype(float) if tukey_alpha > 0
                  else np.ones(Nobs))

        wdm_kw = dict(t0=t0, min_freq=min_freq, max_freq=max_freq,
                      min_time=self.edge_cut * Nf * dt,
                      max_time=(Nt - self.edge_cut) * Nf * dt, force_backend=bname)
        wdm_set_real = WDMSettings(Nf, Nt, dt, is_complex=False, **wdm_kw)
        wdm_set_complex = WDMSettings(Nf, Nt, dt, is_complex=True, **wdm_kw)

        # GB TD-on-the-fly generator: its wave_gen drives the backend FD-gen used by
        # both the reference producer and the per-call kernel.
        t_tdi = np.linspace(t_arr[0], t_arr[-1], 16384)
        gb_gen = GBTDIonTheFly(t_tdi, Tobs, t_ref, 1.0 / dt, 1,
                               tdi_config=tdi_config, orbits=orbits, tdi_chan="XYZ",
                               force_backend=bname)
        self.tdi_wrap = gb_gen.wave_gen

        # --- data on the WDM band (real + complex) + d_d (all lisatools) ---------
        data_real = TDSignal(data_td, settings=td_set).transform(wdm_set_real, window=window)
        data_complex = np.asarray(
            TDSignal(data_td, settings=td_set).transform(wdm_set_complex, window=window).arr)
        sens_real = XYZ2SensitivityMatrix(wdm_set_real, model=sens_model)
        self.analysis = AnalysisContainer(data_real, sens_real)
        self.d_d = float(np.real(self.analysis.inner_product()))
        invC_complex = np.asarray(XYZ2SensitivityMatrix(wdm_set_complex, model=sens_model).invC)

        # --- grid + window: taken DIRECTLY from lisatools -----------------------
        ind_min_t = int(wdm_set_real.ind_min_t)
        ind_min_f = int(wdm_set_real.ind_min_f)
        Nt_active = int(wdm_set_real.Nt_active)
        Nf_active = int(wdm_set_real.ind_max_f - wdm_set_real.ind_min_f + 1)
        stride, N_sparse_t, n_sparse_local = sparse_time_grid(Nt, Nt_active, nt_layer)
        window_full = np.asarray(wdm_set_real.window, dtype=np.float64)   # lisatools window

        # --- reference c0 from the GBGPU BACKEND producer (no Python polyphase) --
        ref_params = np.asarray(ref_params, dtype=float).reshape(9)
        layer_df = float(wdm_set_real.layer_df)
        c0_sparse = np.zeros((1, 3, Nf_active, N_sparse_t), dtype=np.complex128)
        c0_dense = np.zeros((1, 3, Nf_active, Nt_active), dtype=np.complex128)
        self.cpp.gb_signal_het_make_reference(
            self.tdi_wrap, c0_sparse, c0_dense, window_full, n_sparse_local,
            np.zeros(1, dtype=np.int32),          # shared-origin full band
            np.ascontiguousarray(ref_params[None]), 1, 9, 1, 2,
            Nf, Nt, Nf_active, Nt_active, nt_layer, N_sparse_t, stride,
            ind_min_t, ind_min_f, layer_df, dt, Tobs, t0,
            3, n_sparse_fd, tukey_alpha,
            _n_cp_kernel_arg(dict(n_cp_build=self.n_cp_build, cp_repr=self.cp_repr)))

        # --- bin-fold coefficients from lisatools (dense c0 x data x invC) -------
        A0, A1, B0, B1, B0nc, B1nc = bin_fold_real(
            data_complex, c0_dense[0], invC_complex, n_sparse_local, stride,
            Nt_active, tdi_type="XYZ")

        self.c0_sparse_all = np.ascontiguousarray(c0_sparse)   # (1, 3, Nf_active, N_sparse_t)
        self.A0_all = np.ascontiguousarray(A0[None]); self.A1_all = np.ascontiguousarray(A1[None])
        self.B0_all = np.ascontiguousarray(B0[None]); self.B1_all = np.ascontiguousarray(B1[None])
        self.B0nc_all = np.ascontiguousarray(B0nc[None]); self.B1nc_all = np.ascontiguousarray(B1nc[None])
        self.window_full = window_full
        self.n_sparse_local = n_sparse_local
        self.params_ref_all = np.ascontiguousarray(ref_params.reshape(1, 9))

        # keep-alives: the kernel reads C++ pointers held inside self.tdi_wrap;
        # keep the Python objects that own that state alive for the object lifetime.
        self._keep_alive = dict(gb_gen=gb_gen, orbits=orbits, tdi_config=tdi_config,
                                td_set=td_set, wdm_set_real=wdm_set_real,
                                wdm_set_complex=wdm_set_complex, window=window)
        self._g = dict(Nf=Nf, Nt=Nt, Nf_active=Nf_active, Nt_active=Nt_active,
                       nt_layer=nt_layer, N_sparse_t=N_sparse_t, stride=stride,
                       ind_min_t=ind_min_t, ind_min_f=ind_min_f, layer_df=layer_df,
                       dt=dt, Tobs=Tobs, t0=t0, n_sparse_fd=n_sparse_fd,
                       tukey_alpha=tukey_alpha, max_r=max_r, m_half=self.m_half,
                       n_cp_build=self.n_cp_build, cp_repr=self.cp_repr)

    @property
    def xp(self):
        """module: The backend array module (``numpy`` or ``cupy``)."""
        return self.backend.xp


    _v4_band_arrays = None

    def _make_v4_band_arrays(self):
        """Host-side cardinal weights for the V4 BANDED evaluation mode.

        The knot-values -> pixel-values map of a fixed-knot cubic spline is
        a constant linear operator whose rows decay geometrically (~0.27 per
        knot), so each pixel value is a short dot product against a window of
        node values.  ``v4_band`` (half-band) selects the truncation: 12 ->
        ~1e-7, 16 -> ~1e-9 relative, both far below the pipeline's floors.
        ``v4_band = 0`` returns empty arrays and the kernel takes the
        cooperative spline-solve path instead (both live in one binary so the
        two are directly comparable).

        Built lazily on the first v4 / v5 / F-stat call and cached on
        ``_v4_band_arrays``.

        Returns:
            tuple: ``(weights, j0, W)``: ``weights`` float64 ``(N_sparse_t * W,)`` and
            ``j0`` int32 ``(N_sparse_t,)`` (first knot of each pixel's window) on the
            backend, ``W = 2 * v4_band``. With ``v4_band <= 0``: 1-element zero arrays
            and ``W = 0``.
        """
        xp = self.xp
        g = self._g
        band = int(g.get("v4_band", 0))
        if band <= 0:
            return (xp.zeros(1, dtype=xp.float64),
                    xp.zeros(1, dtype=xp.int32), 0)
        from scipy.interpolate import CubicSpline
        import numpy as _np
        K = int(g["v4_knots"])
        tau_k = _np.linspace(0.0, g["Tobs"], K)
        # n_sparse_local lives on the DEVICE under a CUDA backend; the
        # cardinal weights are built once on the host with scipy, so pull
        # it across explicitly (cupy refuses implicit conversion).
        _nsl = self.n_sparse_local
        _nsl = _nsl.get() if hasattr(_nsl, "get") else _np.asarray(_nsl)
        n_glob = (g["ind_min_t"] + _nsl[0]
                  + _np.arange(g["N_sparse_t"]) * g["stride"])
        t_pix = n_glob * g["Nf"] * g["dt"]          # tau at the sparse pixels
        dt_k = tau_k[1] - tau_k[0]
        W = 2 * band
        w_out = _np.zeros((len(t_pix), W))
        j0_out = _np.zeros(len(t_pix), dtype=_np.int32)
        eye = _np.eye(K)
        # cardinal columns evaluated at the pixel times, then truncated to
        # the window centred on each pixel's own knot interval
        L = CubicSpline(tau_k, eye, axis=0)(t_pix)   # (n_pix, K)
        for b in range(len(t_pix)):
            seg = int(_np.clip(t_pix[b] / dt_k, 0, K - 2))
            j0 = int(_np.clip(seg - band + 1, 0, max(K - W, 0)))
            j0_out[b] = j0
            w_out[b] = L[b, j0:j0 + W]
        return (xp.asarray(_np.ascontiguousarray(w_out.ravel())),
                xp.asarray(j0_out), W)

    #: Measured ``n_r`` tiers: ``(T_obs/yr upper bound, n_r)``, ascending.
    #: A baseline at or below a bound takes that row; anything past the last
    #: row takes :attr:`_NR_DEFAULT`. Same shape as ``get_N``'s tiered
    #: lookups -- a table of measurements, deliberately NOT a fitted formula.
    #:
    #: Every row is an anchor that was actually swept with LAT
    #: ``scripts/gb_chunked_het/gb_sighet_tier_assess.py`` (its
    #: ``ii16``/``ii32``/``ii64`` columns ARE this sweep), 8 references x 5
    #: displacement directions x 5 tiers, against the tiered budget
    #: ``allowed(T) ~ max(0.1, T/100)``.
    #:
    #: **Do not interpolate between rows and do not add a row that was not
    #: measured** -- an unmeasured baseline should fall through to the safe
    #: default, not to a guess.
    _NR_TIERS = (
        # 0.25 yr (3 mo), 2026-08-09: n_r=32 is indistinguishable from 64 at
        # every tier -- worst |dLL| 0.052 vs 0.060 at T=1000, ordering
        # flipping inside noise below that, and 100% pass everywhere.
        # n_r=16 also passes 100% but leaves only 1.6x margin at T=10 -- the
        # binding tier -- versus 33x for 32, so the extra 2x is not worth it.
        (0.25, 32),
    )
    #: Baselines past the last measured tier.
    #:
    #: 1.0 yr, 2026-08-10 (same harness, 8 refs x 5 dirs): the picture
    #: INVERTS -- worst |dLL| / pass-rate at T=1000 is
    #: ``n_r=16 -> 350 / 68%``, ``32 -> 49.6 / 85%``, ``64 -> 26.5 / 98%``.
    #: So 32 genuinely IS too coarse at 1 yr, which is what the v4/v5
    #: shootout found; it never contradicted the 0.25 yr row above, because
    #: n_r is a function of T_obs and the two were measured at different
    #: ones. Medians stay small at every n_r (0.09 at T=1000 for 64) -- it is
    #: the WORST references that blow up, so median-only checks miss this.
    #:
    #: NOTE: at 1 yr even n_r=64 does not reach 100% (92-98% by tier). That
    #: residual is NOT an n_r problem -- raising nodes has clearly saturated
    #: by 64 -- it is the known hard-reference population (see the ref02
    #: builder-slip case in gb_sighet_tier_assess.py). Do not try to buy it
    #: back with more nodes.
    _NR_DEFAULT = 64

    def _resolve_v3_nodes(self, x, di):
        """Node count for the v3 ratio build.

        ``v3_n_nodes > 0`` = fixed (the explicit ``SIGHET_V3_NODES`` knob; at least 4);
        ``<= 0`` (e.g. ``-1``) = look the baseline up in :attr:`_NR_TIERS`. The 9mo /
        12mo runs use the fixed 64. ``x`` and ``di`` are unused (kept for the call
        signature). Used by the v3 / v4 / v5 scorers and the F-stat as the node count.

        The lookup keys on ``T_obs`` ALONE. Two reasons, both measured:

        * **Displacement does not need a term.** The 0.25 yr sweep held
          ``n_r = 32`` across the whole displacement range the sampler can
          reach (T=1 through T=1000, the latter being the gate boundary --
          past it candidates are rejected by the trust region / prior
          anyway). So there is nothing for a displacement term to buy inside
          the supported range.
        * **It removes a device sync.** The superseded law reduced a
          per-candidate displacement array to a scalar ``d_max``, forcing one
          device sync per call. A table keyed on a scalar the settings
          already carry needs none.

        Polynomial phase (df0, dfdot) costs no extra nodes at any baseline --
        cubic splines represent it exactly -- so it never enters either way.

        The number does not depend on the SNR of the source, although the lnL
        error grows as SNR^2 x mismatch: see :doc:`/general/todos`.
        """
        g = self._g
        v3 = int(g.get("v3_n_nodes", 0))
        if v3 > 0:
            return max(4, v3)
        from lisaconstants import ASTRONOMICAL_YEAR as _YRSID_SI
        t_yr = float(g.get("Tobs", 0.0) or 0.0) / _YRSID_SI
        if t_yr > 0.0:
            for t_hi, n_tier in self._NR_TIERS:
                if t_yr <= t_hi:
                    return int(n_tier)
        return int(self._NR_DEFAULT)

    # ------------------------------------------------------------------
    # Band-engine mode: sig-het scoring INSIDE the GB special move.
    #
    # Constructed via :meth:`for_band_engine` around a chunked-het
    # GBWDMComputations delegate. Everything the WDM band engine touches
    # (fill_global_wdm / get_ll_wdm / get_swap_ll_wdm / grads) routes to
    # the chunked delegate, EXCEPT get_ll_wdm while an in-model reference
    # is active: setup_in_model() -- called by the move once per picked
    # source batch, at the friends/info-matrix stage, AFTER the sources'
    # templates are removed from the model (so each slot's residual slab
    # contains its own source's signal) -- builds the heterodyne
    # reference (backend c0 producer + lisatools bin-fold) against those
    # residual slabs, and every repeat proposal then scores
    # through the fast sig-het kernel against that CONSTANT reference.
    # clear_in_model() (after the repeat block) reverts get_ll_wdm to the
    # chunked delegate. Dispatch is purely by comp type: settings hand
    # the move THIS class instead of GBWDMComputations, nothing else
    # changes (chunked comps inherit no-op hooks from
    # WDMComputationsBase).
    # ------------------------------------------------------------------

    @classmethod
    def for_band_engine(cls, chunked_comp, *, nt_layer=64, n_sparse_fd=1024,
                        m_active_half_width=2, max_r=0.0, n_cp_build=-1,
                        v3_n_nodes=0, v4_knots=0, v4_band=0, v5=0,
                        tukey_alpha=None, cp_repr=None, lookup_table=None,
                        lookup_n_nodes=-1, lookup_k_coarse=True, anchor_engine=None):
        """Build a data-less engine-mode instance around ``chunked_comp`` (production path).

        This is how the global fit builds its GB / VGB in-model likelihood (LAT
        :func:`lisatools.globalfit.stock.erebor.gb.build_sighet_engine`; for a non-primary
        GPU of a multi-GPU rank, ``source_runtime._build_gb_comp_replica``). The instance is
        created without ``__init__``: it re-initializes the GBGPU backend with the
        delegate's flavor, builds its own ``GBComputationGroupWrap`` and a ``GBTDIonTheFly``
        response wrap (XYZ, 16384 knots) on the delegate's orbits / TDI configuration /
        ``t_ref``, and copies the delegate's grid. No reference is built here; call
        :meth:`setup_in_model` (in-model scoring) or :meth:`setup_fstat_references`
        (F-stat). One INFO line logs the resolved configuration.

        ``nt_layer`` is resolved by ``_resolve_nt_layer``: snapped to the nearest divisor
        of ``Nt``, and for AUTO (-1) clamped to the device's shared memory (read through
        cupy on a CUDA backend). The Tukey alpha must satisfy the EC >= taper rule
        ``ceil(0.5 * tukey_alpha * Nt) <= ind_min_t``: an explicit alpha that breaks it
        raises, an inherited one (``tukey_alpha=None``) is clamped to
        ``2 * ind_min_t / Nt`` with a warning.

        ``lookup_table`` (a ``WDMLookupTable`` or a path, built at the grid's layer
        duration): build the v5 CARRIER reference from the table instead of the FD
        transform (see :meth:`attach_lookup_reference`); ``lookup_n_nodes`` /
        ``lookup_k_coarse`` as in :class:`gbgpu.gblookupcomputations.GBLookupComputations`.
        ``anchor_engine``: ``"chunked"`` / ``"lookup"`` for the carrier anchor offset (see
        ``_update_anchor_offsets``); the env ``SIGHET_ANCHOR_ENGINE`` wins when set. These
        four are not recorded in ``_g`` (the attached scorer is kept on ``_ref_lookup``,
        the engine name on ``_anchor_engine``), so an instance rebuilt from ``_g`` alone,
        as LAT ``_build_gb_comp_replica`` does, has no table and no anchor engine.

        ``max_r=0`` disables the kernel's heterodyne-ratio magnitude clip.
        The clip SILENTLY saturates every candidate whose amplitude ratio
        vs the fixed reference exceeds it — at the old default 5.0 that
        corrupted the likelihood of any in-model proposal beyond
        ``|dlnA| ~ 1.6`` (measured: 62% delta error at +2, driving cold-chain
        ll-bookkeeping runaways over long repeat blocks), while with the
        clip off the expansion is exact in amplitude to at least ratio
        e^8 (~3e-6). The FLOOR_EPS reference floor in the kernel already
        guards the divide-by-small on its own. Set ``max_r > 0`` only as
        a diagnostic.

        ``cp_repr`` picks the control-point representation of the spline
        waveform build and of the v5 node-ratio fit (``"ampph"`` /
        ``"reim"`` / ``"carrier"``; ``None`` -> env ``SIGHET_CP_REPR``,
        default ``"carrier"`` for v5 engines and ``"reim"`` otherwise;
        ``"ampph"`` is the full rollback); see ``_CP_REPRS``.

        ``v5`` selects the V5 scorer (default OFF here -- with ``v5=0`` nothing
        about the v2/v3/v4 paths changes; the LAT settings pass ``v5=1``). It only
        applies when ``v4_knots`` is set, since v5 IS v4 with the
        per-candidate fold scratch eliminated: ``r_sparse``/``dr_sparse``
        are an M-fold replication of ``r_pix`` modulated by one
        candidate-independent bit per (row, pixel), so the bit is
        precomputed in :meth:`setup_in_model` and the fold rebuilds r/dr in
        registers. Per-pixel shared cost falls 528 -> 48 B/point, and the
        arithmetic is unchanged, so v5 is BIT-identical to v4.

        * ``v5 = 0`` -- off; ``v4_knots`` routes to the v4 entry point.
        * ``v5 = 1`` -- v5 kernel with the phase-lifetime shared arena
          (regions with disjoint lifetimes overlaid). ~27.6 KB, constant in
          ``N_sparse_t`` up to N ~ 450, so an A100 should go 1 -> 5
          blocks/SM and an H100 1 -> 7. The production setting (9mo / 12mo).
          With ``v4_band = 0`` the kernel falls back to the flat carve (LAT
          ``check_sighet_build_config`` refuses that combination).
        * ``v5 = 2`` -- v5 kernel with a FLAT carve: same arithmetic, same
          traffic, ~3 blocks/SM. The A/B that isolates the occupancy change
          from everything else, which is the question the experiment exists
          to answer.

        Grid, orbits, TDI configuration, phase reference time, window and
        taper all come from the chunked delegate's ``wdm_settings`` (the
        run's active-band WDM grid), so the two likelihoods are defined on
        identical grids. The compute backend is INHERITED from the chunked
        delegate (cpu or cudaXXx) so in-model scoring runs where the run
        runs; on CUDA the reference coefficients live on-device and every
        repeat proposal scores through the fused shared-memory kernel with
        zero H2D traffic.

        Args:
            chunked_comp (GBWDMComputations): The chunked-het delegate
                (:class:`gbgpu.gbcomps.GBWDMComputations`); its ``wdm_settings``,
                ``orbits``, ``tdi_config``, ``t_ref``, ``d_d``, backend and Tukey alpha are
                used.
            nt_layer (int, optional): Sparse time-grid size (``N_sparse_t =
                Nt_active // (Nt // nt_layer)``); snapped to a divisor of ``Nt``; -1 =
                AUTO. Default ``64``; ``SIGHET_NT_LAYER`` 180 (9mo) / 240 (12mo).
            n_sparse_fd (int, optional): FD samples of the reference build; clamped on
                CUDA to the device's shared memory by every setup call. Default ``1024``
                (production value).
            m_active_half_width (int, optional): Active layers each side of a candidate's
                carrier layer. Default ``2`` (5 layers).
            max_r (float, optional): v2 heterodyne-ratio clip; 0 = off (see above).
                Default ``0.0``.
            n_cp_build (int, optional): Spline control points of the reference build (0 =
                direct, > 1 = explicit, otherwise AUTO). Default ``-1``;
                ``SIGHET_N_CP=256`` in production.
            v3_n_nodes (int, optional): Ratio-spline nodes of the v3 / v4 / v5 fit; 0 =
                off (v2 unless ``v4_knots``), > 0 fixed, < 0 from ``_NR_TIERS``. Default
                ``0``; 64 in production.
            v4_knots (int, optional): Fixed resample knots; > 0 selects v4 (or v5 with
                ``v5``) and enables the F-stat path. Default ``0``; 128 in production.
            v4_band (int, optional): Cardinal-weight half-band; 0 = cooperative spline
                solve. Default ``0``; 16 in production.
            v5 (int, optional): 0 = off, 1 = phase-aliased arena, 2 = flat carve (see
                above). Default ``0``; 1 in production.
            tukey_alpha (float, optional): Tukey alpha as a fraction of the whole
                observation for the reference build. Default ``None`` inherits the
                delegate's resolved alpha (and clamps it, see above); production passes
                ``SIGHET_TUKEY_ALPHA=0.01``. Negative values become 0.
            cp_repr (str, optional): ``"ampph"`` / ``"reim"`` / ``"carrier"``; ``None``
                reads ``SIGHET_CP_REPR`` (default ``"carrier"``, which falls back to
                ``"reim"`` on a non-v5 engine when neither the argument nor the env set it).
                Default ``None``.
            lookup_table (WDMLookupTable or str, optional): GB WDM lookup table (or its
                path); attaches the lookup reference (:meth:`attach_lookup_reference`).
                Default ``None``; production passes the table resolved by
                :func:`lisatools.wdm_lookup_store.resolve_gb_lookup_table`.
            lookup_n_nodes (int, optional): ``n_nodes`` of the lookup scorer; <= 0 = AUTO.
                Default ``-1`` (``GB_LOOKUP_N_NODES``, not set by the launchers).
            lookup_k_coarse (bool, optional): ``k_coarse`` of the lookup scorer. Default
                ``True`` (``GB_LOOKUP_K_COARSE``).
            anchor_engine (str, optional): ``"chunked"`` or ``"lookup"``; ``None`` means
                ``"chunked"`` unless ``SIGHET_ANCHOR_ENGINE`` is set. Default ``None``;
                production passes ``"lookup"``.

        Returns:
            GBSignalHetComputations: The engine-mode instance, with no reference active.

        Raises:
            NotImplementedError: ``max_r > 0`` with ``v3_n_nodes`` or ``v4_knots`` set
                (those kernels take no clip).
            ValueError: An invalid ``nt_layer``; an explicit ``tukey_alpha`` whose taper
                exceeds the time crop ``ind_min_t``; ``cp_repr="carrier"`` on a non-v5
                engine; an unknown ``cp_repr``; a lookup table at a different layer
                duration (from :class:`~gbgpu.gblookupcomputations.GBLookupComputations`).

        Example:
            .. code-block:: python

                from gbgpu.gbsignalhetcomputations import GBSignalHetComputations

                # chunked: the run's GBWDMComputations (gb_info.gb_wdm_comp)
                engine = GBSignalHetComputations.for_band_engine(
                    chunked, nt_layer=180, n_sparse_fd=1024, max_r=0.0, n_cp_build=256,
                    v3_n_nodes=64, v4_knots=128, v4_band=16, v5=1, tukey_alpha=0.01,
                    lookup_table=table_path, anchor_engine="lookup")
        """
        # The |r| clip is a v2-ONLY kernel argument: gb_signal_het_v3_get_ll
        # and gb_signal_het_v4_get_ll (which v5 also routes through) take no
        # max_r at all, so on those paths the clip is unconditionally OFF.
        # That is the CORRECT setting -- and it is the default -- but a
        # request for max_r > 0 on a v3/v4/v5 engine used to be accepted and
        # then silently ignored, so a diagnostic sweep of the knob would have
        # produced identical numbers at every value and read as "the clip
        # does not matter". Refuse it instead.
        if float(max_r) > 0.0 and (int(v3_n_nodes) or int(v4_knots)):
            raise NotImplementedError(
                f"max_r={float(max_r)} was requested, but the "
                f"{'v4/v5' if int(v4_knots) else 'v3'} likelihood kernel "
                "takes no heterodyne-ratio clip -- it would be silently "
                "ignored. Use max_r=0 (the default, clip off), or run the v2 "
                "path (v3_n_nodes=0, v4_knots=0) if you specifically need "
                "the clip as a diagnostic."
            )
        wdm = chunked_comp.wdm_settings
        self = cls.__new__(cls)
        # backend name is "gbgpu_<flavor>"; re-passing the plain flavor
        # through our ctor re-prefixes it.
        _flavor = chunked_comp.backend.name.split("_", 1)[1]
        FastLISAResponseParallelModule.__init__(self, force_backend=_flavor)
        self.cpp = self.backend.GBComputationGroupWrap()
        self.chunked = chunked_comp
        self.m_half = int(m_active_half_width)

        Nf, Nt = int(wdm.Nf), int(wdm.Nt)
        dt = float(wdm.data_dt)
        t0 = float(wdm.t0)
        Tobs = float(wdm.Tobs)
        Nobs = Nf * Nt

        ind_min_t = int(wdm.ind_min_t)
        ind_min_f = int(wdm.ind_min_f)
        Nt_active = int(wdm.Nt_active)
        Nf_active = int(wdm.ind_max_f - wdm.ind_min_f + 1)
        # The polyphase fold identity requires nt_layer to DIVIDE Nt exactly
        # (Nt == nt_layer * stride); the C++ wraps now hard-error otherwise.
        # Production grids need not be power-of-two-friendly (mojito Nt=2160),
        # so the resolver SNAPS the requested value to the nearest divisor of
        # Nt (ties -> the larger, denser side); -1 = AUTO (constant ~35 h
        # sparse spacing, divisor-snapped, device-clamped). See
        # _resolve_nt_layer.
        limit = None
        if getattr(self.backend, "uses_cupy", False):
            try:
                import cupy as _cp

                attrs = _cp.cuda.Device().attributes
                limit = (attrs.get("MaxSharedMemoryPerBlockOptin")
                         or attrs.get("MaxSharedMemoryPerBlock"))
            except Exception:
                limit = None
        nt_layer = _resolve_nt_layer(
            int(nt_layer), Nf, Nt, Nt_active, dt,
            v3_n_nodes=int(v3_n_nodes), v4_knots=int(v4_knots),
            v4_band=int(v4_band), m_half=int(m_active_half_width),
            device_shared_limit=limit)
        stride, N_sparse_t, n_sparse_local = sparse_time_grid(
            Nt, Nt_active, nt_layer)
        # window + sparse grid go straight into the kernels -> device-resident
        # on CUDA (self.xp follows the inherited backend).
        self.window_full = self.xp.asarray(
            np.asarray(wdm.window.get() if hasattr(wdm.window, "get")
                       else wdm.window, dtype=np.float64))
        self.n_sparse_local = self.xp.asarray(n_sparse_local)

        # The chunked comp stores the raw ctor value (possibly the -1 AUTO
        # sentinel); the kernels consume the RESOLVED alpha.
        # TUKEY SEMANTICS (root-caused 2026-08-19, the flat ~1.6% h_h bias
        # that showed as the production dissect's high-f 0.984 "deflation").
        # The chunked delegate's resolved alpha is a PER-CHUNK stitching
        # fraction, and its tapered chunk edges are DISCARDED via n_pad --
        # net zero effect on the stitched template. THIS engine's kernels
        # apply tukey_alpha as a fraction of the WHOLE OBSERVATION
        # (make_reference / gb_run_fd_wave_tdi: "first/last alpha/2 fraction
        # of the N sparse samples") and the tapered region is KEPT. The same
        # number therefore means an 8x wider window here, and inheriting the
        # delegate's 0.05 put a 54-layer taper against a 20-layer time crop
        # -- 34 suppressed layers per side INSIDE the active region,
        # violating the EC >= taper rule (see _recommended_edge_cut and the
        # 2026-06-18 real-projection notes: "sig-het uses the SAME edge-cut
        # as dense/chunked (EC >= taper)"). Measured: alpha 0.05 -> h_h
        # deficit 1.02%; alpha <= 2*ind_min_t/Nt -> exact (1.0000).
        #
        # tukey_alpha=None keeps the legacy inheritance for byte-compat;
        # pass it EXPLICITLY (pinned-alpha policy) -- and either way the
        # EC >= taper guard below refuses the silent-bias configuration.
        _explicit_tukey = tukey_alpha is not None
        if tukey_alpha is None:
            tukey_alpha = float(getattr(
                chunked_comp, "resolved_tukey_alpha",
                getattr(chunked_comp, "tukey_alpha", 0.0)))
        tukey_alpha = float(tukey_alpha)
        if tukey_alpha < 0.0:
            tukey_alpha = 0.0

        tdi_config = chunked_comp.tdi_config
        orbits = chunked_comp.orbits
        t_tdi = np.linspace(t0, t0 + (Nobs - 1) * dt, 16384)
        gb_gen = GBTDIonTheFly(t_tdi, Tobs, float(chunked_comp.t_ref),
                               1.0 / dt, 1, tdi_config=tdi_config,
                               orbits=orbits, tdi_chan="XYZ",
                               force_backend=_flavor)
        self.tdi_wrap = gb_gen.wave_gen
        self._keep_alive = dict(gb_gen=gb_gen, orbits=orbits,
                                tdi_config=tdi_config)

        # EC >= taper guard (see the tukey-semantics note above). The taper
        # must be SUBSUMED by the WDM time crop or it suppresses the
        # reference inside the active region -- a silent flat h_h bias.
        _taper_layers = math.ceil(0.5 * tukey_alpha * Nt)
        if _taper_layers > ind_min_t:
            _safe = 2.0 * ind_min_t / Nt
            if _explicit_tukey:
                raise ValueError(
                    f"for_band_engine tukey_alpha={tukey_alpha} tapers "
                    f"{_taper_layers} WDM layers per side but the time crop "
                    f"is only ind_min_t={ind_min_t}: {_taper_layers - ind_min_t} "
                    f"tapered layers per side sit INSIDE the active region "
                    f"and suppress the reference (EC >= taper rule; measured "
                    f"~1% h_h deficit at 0.05/crop 20). Use tukey_alpha <= "
                    f"{_safe:.4f}.")
            logger.warning(
                "for_band_engine: inherited tukey_alpha=%.4f tapers %d "
                "layers/side against a %d-layer crop -- CLAMPING to %.4f so "
                "the taper is subsumed (EC >= taper). Pass tukey_alpha "
                "explicitly to silence this.",
                tukey_alpha, _taper_layers, ind_min_t, _safe)
            tukey_alpha = _safe

        self._g = dict(Nf=Nf, Nt=Nt, Nf_active=Nf_active, Nt_active=Nt_active,
                       nt_layer=int(nt_layer), N_sparse_t=N_sparse_t,
                       stride=stride, ind_min_t=ind_min_t,
                       ind_min_f=ind_min_f, layer_df=float(wdm.layer_df),
                       dt=dt, Tobs=Tobs, t0=t0,
                       n_sparse_fd=int(n_sparse_fd),
                       tukey_alpha=tukey_alpha, max_r=float(max_r),
                       m_half=self.m_half,
                       n_cp_build=_resolve_n_cp(n_cp_build, Tobs),
                       cp_repr=_resolve_cp_repr(cp_repr),
                       v3_n_nodes=int(v3_n_nodes), v4_knots=int(v4_knots),
                       v4_band=int(v4_band), v5=int(v5))
        _is_v5 = bool(int(v4_knots)) and bool(int(v5))
        if (self._g["cp_repr"] == "carrier" and not _is_v5 and cp_repr is None
                and "SIGHET_CP_REPR" not in os.environ):
            self._g["cp_repr"] = "reim"          # the default only applies to v5
        if self._g["cp_repr"] == "carrier" and not _is_v5:
            raise ValueError(
                "cp_repr='carrier' (carrier-only in-model reference) is a v5 scorer mode: "
                "build the engine with v4_knots > 0 and v5 = 1, or use cp_repr='reim'.")
        # RESOLVED-CONFIG ECHO. Nothing else in the stack prints what the
        # sig-het engine actually ended up with: the stock builder logs only
        # "GB in-model likelihood: SIGNAL-HET", run_settings.log does not
        # record these fields, and the values here are the END of a chain of
        # env reads, dataclass defaults, divisor snapping and device clamps.
        # So an accuracy A/B on any of these knobs had no way to confirm the
        # knob took -- and the obvious proxy (kernel wall time) is useless at
        # production batch sizes, which are 24-48 sources and therefore
        # launch-bound, well under the ~256 where the node stage starts to
        # show. Measured 2026-08-18: a 32-vs-128 node A/B moved
        # ``inmodel_repeats`` by 2%, which is neither confirmation nor
        # refutation. One INFO line at build removes that whole class of
        # ambiguity; it fires once per engine.
        logger.info(
            "sig-het engine resolved: v3_n_nodes=%d v4_knots=%d v4_band=%d "
            "v5=%d | nt_layer=%d (stride %d) N_sparse_t=%d n_sparse_fd=%d "
            "n_cp_build=%d cp_repr=%s m_half=%d max_r=%g | Nf=%d Nt=%d "
            "Nt_active=%d Tobs=%.6gs -> sparse spacing %.1f h",
            int(v3_n_nodes), int(v4_knots), int(v4_band), int(v5),
            int(nt_layer), int(stride), int(N_sparse_t), int(n_sparse_fd),
            _resolve_n_cp(n_cp_build, Tobs), self._g["cp_repr"], self.m_half,
            float(max_r),
            Nf, Nt, Nt_active, Tobs, stride * Nf * dt / 3600.0,
        )
        # Deltas are what the in-model repeats consume; keep the chunked
        # delegate's d_d convention so absolute ll values line up too.
        self.d_d = float(getattr(chunked_comp, "d_d", 0.0))
        self._ref_lookup = None
        self._anchor_engine = anchor_engine
        if lookup_table is not None:
            self.attach_lookup_reference(lookup_table, n_nodes=lookup_n_nodes,
                                         k_coarse=lookup_k_coarse)
        self._in_model = None
        self._slot_to_ref = None
        self._slot_to_ref_xp = None
        self._anchor_off = None
        self.c0_mask_all = None
        self._stash_W = None
        self._stash_w_lo = None
        self._stash_windowed = None
        return self

    # ---- in-model stash layout ------------------------------------------
    #: Width in WDM layers of each reference's stash row, and the matching
    #: per-reference ACTIVE-LOCAL window origins. ``_stash_W ==
    #: g["Nf_active"]`` with all-zero ``_stash_w_lo`` is the FULL-BAND
    #: layout (what every scorer understood before the compact-window
    #: port); anything narrower is the compact layout, which only the v5
    #: scorer indexes. ``None`` means "no stash of this class's making" --
    #: the standalone ``__init__`` construction, which is always full-band.
    _stash_W = None
    _stash_w_lo = None
    #: Layout resolved for the CURRENT block, so a mid-block patch can never
    #: disagree with the build (e.g. via an env flip between the two calls).
    _stash_windowed = None
    #: True when B0/B1/B0nc/B1nc hold the carrier-mode COLLAPSED moments
    #: (n, 3 [q], W, Ns) instead of the (n, nch, nch, W, Ns) blocks.
    _stash_collapsed = False
    #: "full" / "collapsed" / "sym" (see setup_in_model).
    _stash_layout = "full"
    #: True when the carrier moments carry the packet first-moment (c1) terms.
    _stash_c1 = False

    def _v5_layout_bits(self) -> int:
        """The v5_mode bits of the current stash layout (0 for the full layout)."""
        return {"collapsed": _V5_COLLAPSED, "sym": _V5_SYM}.get(self._stash_layout, 0)

    def _resolve_stash_layout(self) -> bool:
        """True if this block's stash stays COMPACT (per-reference windows).

        Only the v5 scorer takes the ``(W_slab, w_lo_arr)`` contract; v2 /
        v3 / v4 and the in-kernel scorer index the stash with an Nf_active
        stride and no window origin, so a comp configured for one of those
        must keep the full-band expansion. ``GB_SIGHET_INMODEL_WINDOWED``
        overrides: "0" forces the legacy expansion even under v5 (the
        production rollback lever, and the control arm of the parity gate);
        anything else forces windowing, and raises if the scorer cannot
        read it rather than silently producing garbage.

        Resolved once per block and cached: the mid-block refresh MUST use
        the layout the build used.
        """
        if self._stash_windowed is not None and self._in_model is not None:
            return bool(self._stash_windowed)
        g = self._g
        v5 = bool(g.get("v4_knots", 0)) and bool(int(g.get("v5", 0)))
        knob = os.environ.get("GB_SIGHET_INMODEL_WINDOWED")
        if knob is None:
            windowed = v5
        else:
            windowed = knob != "0"
            if windowed and not v5:
                raise RuntimeError(
                    "GB_SIGHET_INMODEL_WINDOWED asked for the compact "
                    "per-reference stash, but this comp's scorer is not v5 "
                    f"(v4_knots={g.get('v4_knots', 0)}, v5={g.get('v5', 0)}). "
                    "v2/v3/v4 and the in-kernel scorer read the stash with a "
                    "full-band stride and would misindex every row. Build "
                    "the comp with v4_knots>0 and v5=1, or unset the knob.")
        self._stash_windowed = bool(windowed)
        # Say it out loud, ONCE per comp. Same argument as the "sig-het
        # scorer:" line above: nothing else in a run's log distinguishes
        # "the compact stash is live" from "it silently fell back to the
        # full-band expansion", and the two differ by ~35x in stash bytes.
        if not getattr(self, "_stash_layout_logged", False):
            self._stash_layout_logged = True
            logger.info(
                "sig-het in-model stash: %s  [v5=%s, GB_SIGHET_INMODEL_"
                "WINDOWED=%s]",
                "COMPACT per-reference windows" if windowed
                else f"full band (Nf_active={g['Nf_active']})",
                g.get("v5", 0), knob if knob is not None else "unset",
            )
        return bool(windowed)

    def _v5_window_args(self, num_data):
        """``(W_slab, w_lo_arr)`` for the v5 kernel's compact-window contract.

        Falls back to the degenerate full-band pair for a stash this class
        did not build through ``setup_in_model`` (the standalone
        ``__init__`` construction) -- which is exactly what the kernel
        documents as ``W_slab == Nf_active`` + all-zero ``w_lo``.
        """
        xp = self.xp
        if self._stash_W is None:
            return int(self._g["Nf_active"]), xp.zeros(int(num_data),
                                                       dtype=xp.int32)
        return int(self._stash_W), self._stash_w_lo

    def _assert_full_band_stash(self, scorer):
        """Guard the scorers that only understand the full-band layout."""
        if self._stash_W is not None and int(self._stash_W) != int(
                self._g["Nf_active"]):
            raise RuntimeError(
                f"sig-het {scorer} reads the coefficient stash with a "
                f"full-band Nf_active={self._g['Nf_active']} stride, but the "
                f"active stash is COMPACT (W_slab={self._stash_W}). Only the "
                "v5 scorer takes the windowed contract; set "
                "GB_SIGHET_INMODEL_WINDOWED=0 to keep the expansion.")

    def attach_lookup_reference(self, table, *, n_nodes=-1, k_coarse=True):
        """Build the v5 CARRIER reference from a WDM lookup table.

        The carrier-only reference is a unit envelope on the source's common phase:
        exactly the chirping tone the table stores. So its complex WDM coefficients c0
        are one table read per (pixel, layer) at the reference's carrier, and the packet
        first moment c1 is the same B-spline's f-derivative (the lookup scorer's K1
        read) -- no FD build, FFT or polyphase transform (measured against
        ``gb_signal_het_make_reference_carrier``: c0 to ~1e-6 relative, c1 to <= 3e-5 of
        ``|c0|``, the table's own accuracy). The stash fold, the scorer and the anchor are
        unchanged. ``SIGHET_REF_BUILD``: ``auto`` (default: the lookup when a table is
        attached), ``fd`` (force the FD transform), ``lookup`` (require the table).
        Carrier-fold layouts only (sym / collapsed); the ``full`` layout keeps the FD
        build.

        The attached scorer also serves the anchor (``SIGHET_ANCHOR_ENGINE=lookup``) and
        the information matrix (``SIGHET_INFOMAT_ENGINE=lookup``). Called by
        :meth:`for_band_engine` when ``lookup_table`` is given; needs the chunked delegate
        (not available on the standalone constructor path).

        Args:
            table (WDMLookupTable or str): The GB WDM lookup table, or a path to one, built
                at the grid's layer duration.
            n_nodes (int, optional): Response control points of the lookup scorer; <= 0 =
                AUTO. Default ``-1``.
            k_coarse (bool, optional): Coarse-in-time table reads. Default ``True``.

        Returns:
            GBLookupComputations: The attached scorer (also kept on ``_ref_lookup``).

        Raises:
            ValueError: The table's layer duration differs from the grid's.
        """
        from .gblookupcomputations import GBLookupComputations

        self._ref_lookup = GBLookupComputations(self.chunked, table, n_nodes=n_nodes,
                                                k_coarse=k_coarse)
        return self._ref_lookup

    def _ref_build_is_lookup(self, carrier_fold):
        """Whether this setup call builds the reference from the lookup table.

        Reads ``SIGHET_REF_BUILD`` per call (``auto`` default, ``fd``, ``lookup``).

        Args:
            carrier_fold (bool): The block's stash layout is a carrier fold
                (``sym`` / ``collapsed``).

        Returns:
            bool: True for ``auto`` / ``lookup`` with a table attached and a carrier fold.

        Raises:
            ValueError: Unknown ``SIGHET_REF_BUILD`` value.
            RuntimeError: ``SIGHET_REF_BUILD=lookup`` without an attached table or without
                a carrier-fold layout.
        """
        knob = os.environ.get("SIGHET_REF_BUILD", "auto").lower()
        if knob not in ("auto", "fd", "lookup"):
            raise ValueError(f"SIGHET_REF_BUILD={knob!r}: auto, fd or lookup.")
        lk = getattr(self, "_ref_lookup", None)
        if knob == "lookup" and (lk is None or not carrier_fold):
            raise RuntimeError(
                "SIGHET_REF_BUILD=lookup needs an attached lookup table "
                "(attach_lookup_reference / for_band_engine(lookup_table=...)) and a "
                "carrier-fold stash layout.")
        return knob != "fd" and lk is not None and carrier_fold

    #: SIGHET_SETUP_PROFILE=1: setup_in_model calls between summary log lines
    _PROF_EVERY = 200

    def _prof_tick(self, phase, n_refs=None):
        """Phase timer of :meth:`setup_in_model`, armed by ``SIGHET_SETUP_PROFILE=1``.

        ``phase=None`` opens a call; every later tick charges the wall time since the
        previous tick to ``phase`` (``gather``, ``checks``, ``ref_build``, ``fold``,
        ``stash``, ``anchor``); the closing tick passes ``n_refs`` (references built or
        patched by the call). Every ``_PROF_EVERY`` closed calls one INFO line logs the
        mean ms per call per phase, the total ms per call and per reference, and the
        reference build (``fd`` / ``lookup``, i.e. ``SIGHET_REF_BUILD``), then the sums
        reset. On a cupy backend each tick synchronizes the device first so a phase
        is charged its kernels. Off by default: one env read per tick, no sync, no state.
        """
        if os.environ.get("SIGHET_SETUP_PROFILE", "0") != "1":
            return
        if getattr(self.backend, "uses_cupy", False):
            import cupy as _cp

            _cp.cuda.Device().synchronize()
        now = time.perf_counter()
        # created lazily: for_band_engine builds instances without __init__
        prof = self.__dict__.setdefault(
            "_setup_prof", dict(t=now, calls=0, refs=0, sums={}))
        if phase is not None:
            prof["sums"][phase] = prof["sums"].get(phase, 0.0) + (now - prof["t"])
        prof["t"] = now
        if n_refs is None:
            return
        prof["calls"] += 1
        prof["refs"] += int(n_refs)
        if prof["calls"] % self._PROF_EVERY == 0:
            c, r = prof["calls"], max(prof["refs"], 1)
            tot = sum(prof["sums"].values())
            logger.info(
                "[SIGHET_SETUP_PROFILE] %d calls / %d refs (ref build %s): %.2f ms/call, "
                "%.3f ms/ref = %s",
                c, prof["refs"], getattr(self, "_stash_ref_build", "fd"), 1e3 * tot / c,
                1e3 * tot / r,
                "  ".join(f"{k} {1e3 * v / c:.2f}" for k, v in prof["sums"].items()))
            prof.update(calls=0, refs=0, sums={})

    def setup_in_model(self, buffer_aca, params_ref_phys, data_index,
                       N_vals=None) -> bool:
        """Build (or patch) the per-source heterodyne references.

        ``params_ref_phys`` (n, 9): the picked sources' CURRENT physical
        parameters (the heterodyne expansion points). ``data_index`` (n,):
        their buffer slots; the slot's residual slab -- which at this point
        CONTAINS the source's signal (the move removed the template from
        the model just before calling this) -- plus its inverse-PSD slab
        feed the bin-fold. Only the REAL part of the WDM data enters the
        real-projection bin-fold, so the buffer's real residual is the
        exact data-side input.

        INCREMENTAL semantics: with no reference active (block start,
        after clear_in_model) this builds fresh for all given slots. While
        a reference IS active, the given slots must be a subset of the
        existing ones and only THOSE slots' coefficient blocks are
        rebuilt in place -- the move's mid-block drift refresh uses this
        to re-anchor only the sources that walked too far from their
        expansion point. A refreshed source's WINDOW may move, so the
        patch rewrites both the (whole) coefficient rows and that
        reference's ``_stash_w_lo`` origin. Returns True so callers can
        tell an active sig-het setup from the no-op hooks (which return
        None).

        Called through :meth:`gbgpu.gb_likelihood.WDMBandLikelihoodEngine.setup_in_model`
        by LAT ``SubBandBuffer.setup_in_model_likelihood``: once per picked source batch
        at the start of an in-model repeat block, and for the mid-block refresh (LAT
        ``recipe.py`` reads ``GB_SIGHET_REFRESH_EVERY`` / ``GB_SIGHET_REFRESH_DPHASE`` into
        the GB move; the 9mo / 12mo launchers set ``25`` / ``0`` with
        ``GB_SIGHET_REFRESH_MIN_BETA=0``, i.e. every 25 repeats each source that has
        drifted from its reference, on every rung, is re-anchored). The reference stays
        fixed between those calls.

        Per call: the stash layout (``_resolve_stash_layout``; compact windows on v5),
        the carrier-fold layout (``SIGHET_CARRIER_LAYOUT``, default ``sym``; ``full``
        when not a carrier v5 engine or when the inverse covariance is not
        channel-pair symmetric), the reference source (``SIGHET_REF_BUILD``: lookup
        table or FD transform) and the c1 term (``SIGHET_CARRIER_C1``) are resolved; a
        patch keeps the block's layout and c1 choice. References are built and folded
        in chunks under ``GB_SIGHET_FOLD_MAX_BYTES``. Then the anchor offsets are
        measured (``_update_anchor_offsets``). In production: compact sym stash with
        c1, reference from the lookup table, lookup anchor.

        Args:
            buffer_aca (AnalysisContainerArray): The band buffer (or a holder exposing the
                same attributes). Reads
                ``linear_data_arr[0]`` (flat, viewed as ``(n_slots, 3, Nf_data,
                Nt_active)``) and ``linear_psd_arr[0]`` (XYZ inverse covariance, viewed as
                ``(n_rows, 3, 3, Nf_psd, Nt_active)``). On narrow-slab buffers
                ``band_slab_Nf`` / ``slab_min_f`` (per-slot absolute first layer) give the
                slab window (``Nf_data = band_slab_Nf``); otherwise ``Nf_data =
                Nf_active`` and a carrier-centred window is used. A shared-psd mirror
                exposes ``psd_row_index`` (slot -> full-band psd row, ``Nf_psd =
                Nf_active``).
            params_ref_phys (xp.ndarray): ``(n, 9)`` physical parameters of the
                references (copied; the caller's array is never aliased).
            data_index (xp.ndarray): ``(n,)`` int buffer slots of the references (host or
                device).
            N_vals (xp.ndarray, optional): Ignored (band-engine hook signature).

        Returns:
            bool: Always ``True``.

        Raises:
            NotImplementedError: ``linear_psd_arr[0]`` is not an XYZ ``3 x 3`` layout.
            ValueError: An unknown ``SIGHET_CARRIER_LAYOUT``, ``SIGHET_REF_BUILD`` or
                ``SIGHET_ANCHOR_ENGINE`` value.
            RuntimeError: ``GB_SIGHET_INMODEL_WINDOWED`` forces windowing on a non-v5
                engine; ``SIGHET_REF_BUILD=lookup`` or ``SIGHET_ANCHOR_ENGINE=lookup``
                without an attached table; a patch slot outside the block or without a
                reference; a patch that would change the stash width or layout.
        """
        g = self._g
        self._prof_tick(None)
        self._clamp_n_sparse_fd_for_device()
        # Stash layout FIRST: a misconfiguration (windowing forced onto a
        # scorer that cannot read it) must raise before the reference build,
        # not after it.
        windowed = self._resolve_stash_layout()
        nch = 3
        xp = self.xp
        # host copy of the slot ids for the slot->ref map bookkeeping.
        slots = np.asarray(
            data_index.get() if hasattr(data_index, "get") else data_index,
            dtype=int)
        # FORCED device-side copy: params_ref_all must never alias the
        # caller's array (the mid-block patch writes into it). xp.asarray
        # of a host array uploads on CUDA; xp.array(copy=True) covers the
        # already-on-device case.
        refs = xp.array(xp.asarray(params_ref_phys), dtype=float,
                        copy=True).reshape(-1, 9)
        n = refs.shape[0]

        # ---- WINDOWED reference build (EXACT, not an approximation) ------
        # The make_reference kernel only WRITES layers within
        # ceil(n_sparse_fd/Nt)+1 of each reference's carrier; c0 is
        # identically ZERO outside that window, so every bin-fold
        # coefficient outside it is exactly zero too (A ~ data*invC*c0,
        # B ~ c0*invC*c0). All heavy work therefore restricts to a
        # constant-width window of W layers per reference:
        #
        #   * the backend runs PER SOURCE with the grid's ind_min_f SHIFTED
        #     to the window start and Nf_active = W. The kernel's math is
        #     absolute (m_global = ind_min_f + m_local; j_base, kappa and
        #     the parity signs all use m_global), so this is the SAME
        #     computation writing into a compact slab -- no kernel change;
        #   * the bin-fold runs batched over the (n, ..., W, Nt_active)
        #     window slices;
        #   * the results STAY windowed for the v5 scorer, which takes the
        #     window width and per-reference origins as (W_slab, w_lo_arr)
        #     -- see _resolve_stash_layout. For the scorers that only know
        #     the full-band stride they scatter into full-band,
        #     absolutely-indexed arrays (zeros elsewhere == exactly what a
        #     full-band build produced there).
        #
        # This makes the reference build Tobs-independent: full-band it
        # scaled with Nf_active*Nt_active (~2.4 s/source at 1 yr, and a
        # ~54 MB/source dense-c0 transient); windowed it scales with
        # W*Nt_active (W ~ 7-13).
        slab_Nf = getattr(buffer_aca, "band_slab_Nf", None)
        if slab_Nf is not None:
            # NARROW-SLAB buffers (task-b DEFAULT): each slot's slab already
            # IS the validated small window -- the central band plus
            # leakage/guard layers each side, with a per-slot ABSOLUTE layer
            # origin in ``slab_min_f``. The slab doubles as the fold window:
            # the data needs no layer gather at all, and reference c0 beyond
            # the slab edge truncates exactly where the chunked-het task-b
            # kernels truncate, so the two engines score the same domain.
            W = int(slab_Nf)
            _slo = buffer_aca.slab_min_f
            w_lo_host = (np.asarray(
                _slo.get() if hasattr(_slo, "get") else _slo
            )[slots] - int(g["ind_min_f"])).astype(np.int32)
        else:
            # FULL-BAND buffers: carrier-centered window (exact -- see the
            # header comment above; the kernel writes nothing outside it).
            half_ext = (int(math.ceil(g["n_sparse_fd"] / g["Nt"])) + 1
                        + _SIGHET_WINDOW_MARGIN)
            W = min(2 * half_ext + 1, g["Nf_active"])
            f0_host = np.asarray(refs[:, 1].get() if hasattr(refs, "get")
                                 else refs[:, 1])
            m_carrier = np.floor(f0_host / g["layer_df"]).astype(int)
            w_lo_host = np.clip(m_carrier - g["ind_min_f"] - half_ext,
                                0, g["Nf_active"] - W).astype(np.int32)
        w_lo = xp.asarray(w_lo_host)
        layers = w_lo[:, None] + xp.arange(W)[None, :]          # (n, W), local

        # Data-side inputs. The slabs are reshaped VIEWS of the buffer's
        # flat arrays; the per-slot layer width is the slab width on the
        # narrow layout, Nf_active on the full-band one.
        Nf_data = W if slab_Nf is not None else g["Nf_active"]
        res_full = xp.asarray(buffer_aca.linear_data_arr[0]).reshape(
            -1, nch, Nf_data, g["Nt_active"])
        psd_flat = xp.asarray(buffer_aca.linear_psd_arr[0])
        # Shared-psd MIRROR (2026-09-09): a buffer bound to the parent's psd
        # mirror exposes ``psd_row_index`` and its ``linear_psd_arr[0]`` is
        # the parent ACA's per-WALKER full-active-band invC plane, not a
        # per-slot slab stack. Each slot then reads row psd_row_index[slot]
        # at its own active-local layers (the slab origin on the narrow
        # layout, the carrier window on the full-band one) -- the SAME bytes
        # the per-slot fill used to copy into the slot, so the fold inputs
        # are bit-identical either way.
        psd_rows = getattr(buffer_aca, "psd_row_index", None)
        Nf_psd = g["Nf_active"] if psd_rows is not None else Nf_data
        _cell = nch * nch * Nf_psd * g["Nt_active"]
        if (psd_flat.size // _cell) * _cell != psd_flat.size:
            raise NotImplementedError(
                "sig-het in-model setup currently supports the XYZ "
                "cross-channel inverse covariance layout only.")
        invC_full = psd_flat.reshape(-1, nch, nch, Nf_psd, g["Nt_active"])
        sl = xp.asarray(slots)
        ch = xp.arange(nch)
        if psd_rows is not None:
            _pr = xp.asarray(psd_rows)
            rows = _pr[sl]
            invC_w = invC_full[rows[:, None, None, None], ch[None, :, None, None],
                               ch[None, None, :, None],
                               layers[:, None, None, :], :]
            if slab_Nf is not None:
                res_w = res_full[sl]
            else:
                res_w = res_full[sl[:, None, None], ch[None, :, None],
                                 layers[:, None, :], :]
        elif slab_Nf is not None:
            # Slab == window: a plain slot pick copies only the narrow slabs.
            res_w = res_full[sl]
            invC_w = invC_full[sl]
        else:
            # FUSED slot+layer gather: one advanced-index gather pulls only
            # the windowed rows (~W*Nt_active per source) -- the two-step
            # form (full-slab copies, then a layer gather) materialized
            # ~226 MB/source at 1 yr and dominated the windowed setup cost.
            res_w = res_full[sl[:, None, None], ch[None, :, None],
                             layers[:, None, :], :]
            invC_w = invC_full[sl[:, None, None, None], ch[None, :, None, None],
                               ch[None, None, :, None],
                               layers[:, None, None, :], :]

        self._prof_tick("gather")

        # Compact windowed c0 slabs -- ONE batched backend call. The kernel
        # takes the per-ref window origins as ``w_lo_arr`` (active-local,
        # added to ind_min_f per reference inside), writing each reference's
        # compact W-wide slab. This replaced a per-source Python loop whose
        # ~8.4 ms/source of per-call GPU API overhead scaled linearly with
        # the block (50 s/iteration at nwalkers=64) and cancelled the
        # sig-het likelihood win.
        # DENSE-TRANSIENT CHUNKING (user ruling 2026-09-09: "c0_dense_w is only
        # needed during the reference build -- batch it"). The kernel writes
        # each reference's dense c0 (nch x W x Nt_active complex128 = 2.04
        # MB/source at 1 yr) and the bin-fold consumes it; nothing downstream
        # needs more than one chunk resident. Allocating it for the FULL
        # batch put ~520 MB (n=256) of transient on the device that scaled
        # with the in-model pool -- one of the two things the
        # GB_INMODEL_SETUP_BATCH staging cap existed to bound. Now: the
        # reference build and the fold run chunk by chunk over the SAME byte
        # budget the fold already used (GB_SIGHET_FOLD_MAX_BYTES), which now
        # honestly counts the dense c0 next to the <h|h> intermediates
        # (Ec + En) it was sized for, so ONE knob bounds the whole build
        # transient at any pool size. The sparse c0 stays full-batch: the
        # scorer consumes it and it is small (n x nch x W x N_sparse_t;
        # 14 MB at n=256, 1 yr).
        #
        # Bit-identical to the unchunked build: make_reference's per-row
        # math is independent across references (rows 0..k-1 of what it is
        # handed), and the fold was already chunked on this axis. The dense
        # buffer is allocated ONCE at chunk size and reused for every full
        # chunk; only a final partial chunk gets its own exact-size buffer,
        # so the kernel is never handed a strided view as an OUTPUT (inputs
        # are sliced views, as the fold already did). Zeroed before each
        # reuse because the kernel writes only inside each reference's
        # window and the fold reads the whole slab.
        c0_sparse_w = xp.zeros((n, nch, W, g["N_sparse_t"]),
                               dtype=xp.complex128)
        # CARRIER-mode stash layouts (the carrier fold: second moment + packet
        # first moment, _collapsed_carrier_fold), resolved per build -- a
        # mid-block patch must keep the block's layout:
        #   "sym":       THE DEFAULT. Any channel-symmetric iC (the unequal-arm
        #                production noise included): moments per unique
        #                channel pair, the full layout's 45 units per pixel;
        #   "collapsed": opt-in (SIGHET_CARRIER_LAYOUT=collapsed) for equal-arm
        #                noise only (iC = a I + b J): (a, b) moments, 21 units;
        #                anything else takes "sym";
        #   "full":      the nch x nch bin fold (non-carrier modes,
        #                SIGHET_CARRIER_LAYOUT=full or the legacy
        #                SIGHET_CARRIER_COLLAPSE=0) -- no second moment, no c1.
        _knob = os.environ.get("SIGHET_CARRIER_LAYOUT", "sym").lower()
        if os.environ.get("SIGHET_CARRIER_COLLAPSE", "1") == "0":
            _knob = "full"
        if _knob not in ("sym", "collapsed", "full"):
            raise ValueError(f"SIGHET_CARRIER_LAYOUT={_knob!r}: sym, collapsed or full.")
        _carrier_v5 = (g.get("cp_repr") == "carrier" and bool(g.get("v4_knots", 0))
                       and bool(int(g.get("v5", 0))) and _knob != "full")
        if not _carrier_v5:
            layout = "full"
        elif _knob == "collapsed" and _invc_channel_symmetric(invC_w, xp):
            layout = "collapsed"
        elif _invc_pair_symmetric(invC_w, xp):
            layout = "sym"
        else:
            layout = "full"
            if not getattr(self, "_warned_asym_invc", False):
                self._warned_asym_invc = True
                logger.warning(
                    "sig-het carrier mode: the inverse covariance is not symmetric "
                    "in its channel pair; falling back to the full nch x nch stash "
                    "WITHOUT the second moment / c1 (the anchor correction applies).")
        carrier_fold = layout in ("collapsed", "sym")
        self._prof_tick("checks")
        if self._in_model is not None and layout != self._stash_layout:
            raise RuntimeError(
                "sig-het in-model patch would change the stash layout "
                f"({self._stash_layout} -> {layout}); clear and rebuild instead.")
        # Packet first moment (the envelope slope across each wavelet's time
        # support; _collapsed_carrier_fold). Resolved at the block build; a
        # patch keeps the block's choice so every reference folds one model.
        use_c1 = (bool(self._stash_c1) if self._in_model is not None else
                  (carrier_fold and os.environ.get("SIGHET_CARRIER_C1", "1") != "0"))
        if use_c1 and not carrier_fold:
            raise RuntimeError("sig-het c1 term needs a carrier-fold stash layout.")
        per_src_bytes = (2 * nch * nch * W * g["Nt_active"] * 16    # Ec + En
                         + (2 if use_c1 else 1)
                         * nch * W * g["Nt_active"] * 16)            # dense c0 (+ c1)
        chunk = max(1, min(n, _SIGHET_FOLD_MAX_BYTES // max(per_src_bytes, 1)))
        if carrier_fold and getattr(self, "_window_dj_arr", None) is None:
            self._window_dj_arr = _window_dj(self.window_full, xp)
        w_lo_dev = xp.ascontiguousarray(xp.asarray(w_lo_host, dtype=xp.int32))
        # Carrier mode: the reference is the same carrier in every channel, so
        # the collapsed path emits ONE channel (c0, plus the c1 first moment
        # from the same FD build) and broadcasts it -- the dense transform is
        # the setup's dominant cost and scales with the channel count.
        nch_ref = 1 if carrier_fold else nch
        _cp_code = _n_cp_kernel_arg(
            g, allow_carrier=bool(g.get("v4_knots", 0)) and bool(int(g.get("v5", 0))))

        ref_lookup = self._ref_build_is_lookup(carrier_fold)
        self._stash_ref_build = "lookup" if ref_lookup else "fd"

        def _make_ref(sparse_out, dense_out, c1_out, s0, k0):
            if ref_lookup:
                # c0 / c1 straight from the table (c1 already in _c1_scale units);
                # the sparse c0 is the dense one at the sparse pixels
                self._ref_lookup.make_carrier_reference(
                    refs[s0:s0 + k0], w_lo_dev[s0:s0 + k0], W,
                    c0_dense=dense_out.reshape(k0, W, g["Nt_active"]),
                    c1_dense=c1_out.reshape(k0, W, g["Nt_active"]))
                sparse_out[...] = dense_out[..., self.n_sparse_local]
                return
            args = (self.n_sparse_local,
                    xp.ascontiguousarray(w_lo_dev[s0:s0 + k0]),
                    xp.ascontiguousarray(refs[s0:s0 + k0]), k0, 9, 1, 2,
                    g["Nf"], g["Nt"], W, g["Nt_active"],
                    g["nt_layer"], g["N_sparse_t"], g["stride"],
                    g["ind_min_t"], g["ind_min_f"],
                    g["layer_df"], g["dt"], g["Tobs"], g["t0"],
                    nch, g["n_sparse_fd"], g["tukey_alpha"], _cp_code)
            if carrier_fold:
                self.cpp.gb_signal_het_make_reference_carrier(
                    self.tdi_wrap, sparse_out, dense_out, c1_out,
                    self.window_full, self._window_dj_arr, *args)
            else:
                self.cpp.gb_signal_het_make_reference(
                    self.tdi_wrap, sparse_out, dense_out, self.window_full, *args)

        c0_dense_buf = xp.zeros((chunk, nch_ref, W, g["Nt_active"]),
                                dtype=xp.complex128)
        c0_dense_w = None   # bound even if n == 0, so the del below is safe
        folds = []
        for s in range(0, n, chunk):
            k = min(chunk, n - s)
            if k == chunk:
                c0_dense_w = c0_dense_buf
                c0_dense_w[...] = 0.0
            else:
                c0_dense_w = xp.zeros((k, nch_ref, W, g["Nt_active"]),
                                      dtype=xp.complex128)
            c0_sparse_chunk = xp.zeros((k, nch_ref, W, g["N_sparse_t"]),
                                       dtype=xp.complex128)
            # c1 (the packet first moment) comes out of the same carrier build
            c1_dense_w = (xp.zeros((k, 1, W, g["Nt_active"]), dtype=xp.complex128)
                          if carrier_fold else None)
            _make_ref(c0_sparse_chunk, c0_dense_w, c1_dense_w, s, k)
            c0_sparse_w[s:s + k] = c0_sparse_chunk      # broadcasts a 1-channel build
            if use_c1 and not ref_lookup:
                c1_dense_w *= _c1_scale(g["Nt"])
            self._prof_tick("ref_build")
            if carrier_fold:
                folds.append(_collapsed_carrier_fold(
                    res_w[s:s + k], c0_dense_w, invC_w[s:s + k],
                    self.n_sparse_local, g["stride"], g["Nt_active"],
                    c1_dense=c1_dense_w if use_c1 else None, layout=layout))
            else:
                folds.append(bin_fold_real(
                    res_w[s:s + k], c0_dense_w, invC_w[s:s + k],
                    self.n_sparse_local, g["stride"], g["Nt_active"],
                    tdi_type="XYZ"))
            self._prof_tick("fold")
        del c0_dense_buf, c0_dense_w

        # Row helper for the full-band stash expansion below. The scatters
        # use direct advanced-index ASSIGNMENT, not xp.put_along_axis: cupy
        # only grew put_along_axis in v13 and the cluster envs run older
        # cupy (numpy-only local validation cannot see cupy API-surface
        # gaps -- same environment-trap family as module-level ``cp``).
        rows = xp.arange(n)

        if len(folds) == 1:
            A0s, A1s, B0s, B1s, B0ncs, B1ncs = folds[0]
        else:
            A0s, A1s, B0s, B1s, B0ncs, B1ncs = [
                xp.concatenate(parts, axis=0) for parts in zip(*folds)
            ]

        # ---- stash layout: COMPACT windows, or the legacy full-band --------
        # WINDOWED (v5 scorers): keep exactly what the fold produced. The
        # scorer takes the window width and the per-reference active-local
        # origins as (W_slab, w_lo_arr) and skips active-band rows that fall
        # off a reference's window -- which is where the full-band layout
        # held exact zeros, so the two are bit-identical. At the production
        # narrow-slab settings this is the whole point of the change: W = 5
        # of Nf_active = 179 layers, i.e. ~97% of the seven stash arrays
        # were zeros. (~8 GB/refresh at GB_INMODEL_SETUP_BATCH=256,
        # N_sparse_t=256 -> ~0.23 GB.)
        #
        # FULL-BAND: v2 / v3 / v4 / the in-kernel scorer index the stash with
        # an Nf_active stride and no window origin, so a comp configured for
        # one of those keeps the expansion. Nothing silently mixes layouts:
        # the choice is resolved ONCE per block (see _resolve_stash_layout,
        # called at the top of this method) and every consumer asserts
        # against ``self._stash_W``.
        if windowed:
            c0_sparse = xp.ascontiguousarray(c0_sparse_w)
            A0s, A1s = (xp.ascontiguousarray(A0s), xp.ascontiguousarray(A1s))
            B0s, B1s = (xp.ascontiguousarray(B0s), xp.ascontiguousarray(B1s))
            B0ncs = xp.ascontiguousarray(B0ncs)
            B1ncs = xp.ascontiguousarray(B1ncs)
            stash_W = int(W)
        else:
            # Scatter the compact window results into full-band stash arrays
            # (absolute layer indexing, zeros outside -- the consumer kernel
            # is unchanged). A-blocks: (n, nch, Nf_active, N_sparse_t),
            # axis 2; B-blocks: (n, nch, nch, Nf_active, N_sparse_t), axis 3.
            def _expand_A(vals):
                out = xp.zeros((n, nch, g["Nf_active"], g["N_sparse_t"]),
                               dtype=xp.complex128)
                out[rows[:, None, None], ch[None, :, None],
                    layers[:, None, :], :] = vals
                return out

            def _expand_B(vals):
                out = xp.zeros((n, nch, nch, g["Nf_active"], g["N_sparse_t"]),
                               dtype=xp.complex128)
                out[rows[:, None, None, None], ch[None, :, None, None],
                    ch[None, None, :, None],
                    layers[:, None, None, :], :] = vals
                return out

            c0_sparse = _expand_A(c0_sparse_w)
            A0s, A1s = _expand_A(A0s), _expand_A(A1s)
            # collapsed moments are (n, 3 [q], W, Ns): A-shaped
            _eB = _expand_A if layout == "collapsed" else _expand_B
            B0s, B1s = _eB(B0s), _eB(B1s)
            B0ncs, B1ncs = _eB(B0ncs), _eB(B1ncs)
            stash_W = int(g["Nf_active"])
        # The |c0| row-floor mask is the ONLY thing the fold needs from c0,
        # and it depends only on the reference -- so build it here, once,
        # instead of in every candidate's block. See _c0_row_mask_bits.
        # (The floor is a per-(ref, channel, layer) row reduction, so a
        # compact c0 gives bit-for-bit the window rows of the expanded
        # mask; the rows it drops were all-zero c0 -> all-clear bits.)
        c0_mask = _c0_row_mask_bits(c0_sparse, xp)
        # Per-reference ACTIVE-LOCAL window origins, in the same row order as
        # the stash. All-zero on the full-band layout, which is the kernel's
        # documented degenerate case.
        w_lo_stash = (xp.ascontiguousarray(xp.asarray(w_lo_host,
                                                      dtype=xp.int32))
                      if windowed else xp.zeros(n, dtype=xp.int32))

        if self._in_model is not None:
            # Mid-block PATCH: re-anchor only the given slots (the move's
            # drift refresh). They must already carry a reference. Full-ROW
            # assignment (never a partial write inside a row) so a shifted
            # window cannot leave stale coefficients behind -- on the
            # windowed layout the row IS the window, so the shift is carried
            # by ``_stash_w_lo`` and the whole W-wide row is overwritten.
            # Forget to update w_lo and a refreshed source whose window moved
            # would read its new coefficients at the OLD absolute layers.
            if int(slots.max()) >= len(self._slot_to_ref):
                raise RuntimeError(
                    "sig-het in-model patch hit a slot outside the "
                    "block's reference set.")
            ref_idx = self._slot_to_ref[slots]
            if np.any(ref_idx < 0):
                raise RuntimeError(
                    "sig-het in-model patch hit a slot with no reference; "
                    "mid-block refreshes must target the block's slots.")
            if int(stash_W) != int(self._stash_W):
                # A mid-block width change would silently misindex every
                # row (the stride is baked into the stash). Cannot happen
                # with a stable buffer + engine, so make it loud.
                raise RuntimeError(
                    f"sig-het in-model patch changed the stash window width "
                    f"({self._stash_W} -> {stash_W}); the block's stash "
                    "stride is fixed at build time. Clear the reference and "
                    "rebuild instead of patching.")
            self.c0_sparse_all[ref_idx] = c0_sparse
            self.c0_mask_all[ref_idx] = c0_mask
            self.A0_all[ref_idx] = A0s
            self.A1_all[ref_idx] = A1s
            self.B0_all[ref_idx] = B0s
            self.B1_all[ref_idx] = B1s
            self.B0nc_all[ref_idx] = B0ncs
            self.B1nc_all[ref_idx] = B1ncs
            self.params_ref_all[ref_idx] = refs
            # THE window shift. Same row order as the coefficient scatters.
            self._stash_w_lo[xp.asarray(ref_idx)] = w_lo_stash
            self._prof_tick("stash")
            self._update_anchor_offsets(buffer_aca, slots, ref_idx)
            self._prof_tick("anchor", n_refs=n)
            return True

        # The coefficient stash is the per-block CACHE: built once here (on
        # the run's device), then reused by every repeat-proposal get_ll
        # with no further host<->device traffic. (Freshly allocated by the
        # fold / expanders above, so already contiguous.)
        self.c0_sparse_all = c0_sparse
        # v5's view of c0. Cheap (1/128 the size of c0_sparse_all) and built
        # unconditionally so the v5 A/B never carries a setup-cost asymmetry
        # against v4; v2/v3/v4 simply never read it.
        self.c0_mask_all = c0_mask
        self.A0_all = A0s
        self.A1_all = A1s
        self.B0_all = B0s
        self.B1_all = B1s
        self.B0nc_all = B0ncs
        self.B1nc_all = B1ncs
        self.params_ref_all = refs
        self._stash_W = stash_W
        self._stash_w_lo = w_lo_stash
        self._stash_collapsed = layout == "collapsed"
        self._stash_layout = layout
        self._stash_c1 = use_c1

        slot_map = np.full(int(slots.max()) + 1, -1, dtype=int)
        slot_map[slots] = np.arange(n)
        self._slot_to_ref = slot_map
        # Device mirror for the per-repeat hot path (get_ll_wdm); the host
        # copy above stays for the once-per-refresh patch bookkeeping.
        self._slot_to_ref_xp = xp.asarray(slot_map)
        self._in_model = True
        self._anchor_off = None
        self._prof_tick("stash")
        self._update_anchor_offsets(buffer_aca, slots, np.arange(n))
        self._prof_tick("anchor", n_refs=n)
        return True

    def _update_anchor_offsets(self, buffer_aca, slots, ref_idx):
        """Carrier mode: the exact-minus-sig-het ln L AT each (re)built reference.

        The carrier-only reference makes the v5 deltas accurate at every
        inclination, but its fold carries the full envelope's sub-stride
        curvature, so ln L at the reference itself is off by a smooth,
        SNR^2-scaling amount (measured 0.5 / 1.5 lnL median / max at SNR 100,
        6 months). That offset cancels inside a cell but not across cells
        (vertical swaps), so it is measured once per reference with the exact
        chunked delegate and removed in ``get_ll_wdm`` (applied to h_h, which
        is phase-independent, so the phase-max quadrature path inherits it).

        ``SIGHET_ANCHOR_CORRECT``: ``1`` (default) always; ``0`` never; ``auto``
        skips it on the carrier-fold layouts (sym / collapsed with c1). The
        exact-fold layouts leave a residual template error of ~2e-4 at low-f
        edge-on sources (first cluster GPU probe, 3 months: zero-data h_h ratio
        up to 1.0005 with the correction off); a data = source gate hides it
        (the anchor error is then second order, ~3e-4 lnL at SNR 100), real
        residuals do not. Cost: one batched scoring per setup call. With the chunked
        delegate that is ~20 ms PER CALL at production block sizes (8-64
        references; H100, 180 d: chunked 2.6 ms / row at 8 rows, 0.33 ms at 64 --
        the "0.1 s per 2048 references" large-batch figure does not apply), which
        is what grew the in-run setup (6mo jobs 717 -> 719, +12 s per propose).
        ``SIGHET_ANCHOR_ENGINE=lookup`` scores the anchor with the lookup instead
        (~15x cheaper per call; the 9mo / 12mo setting).

        Only for ``cp_repr == "carrier"``. Stores ``_anchor_off[ref] = ll_exact - ll_sighet``
        (one entry per stash row; reset to ``None`` when skipped). :meth:`get_ll_wdm` adds
        it to ln L and subtracts twice it from ``h_h``. Side effect: one :meth:`get_ll`
        call (overwrites ``last_d_h`` / ``last_h_h``).

        Args:
            buffer_aca (AnalysisContainerArray): The holder passed to
                :meth:`setup_in_model` (scored by the exact engine).
            slots (np.ndarray): ``(k,)`` buffer slots of the (re)built references.
            ref_idx (np.ndarray): ``(k,)`` their stash rows.

        Raises:
            ValueError: Unknown ``SIGHET_ANCHOR_ENGINE`` value.
            RuntimeError: ``lookup`` anchor without an attached table.
        """
        g = self._g
        knob = os.environ.get("SIGHET_ANCHOR_CORRECT", "1").lower()
        exact_fold = self._stash_layout in ("collapsed", "sym") and bool(self._stash_c1)
        if (g.get("cp_repr") != "carrier" or knob == "0"
                or (knob != "1" and exact_fold)):
            self._anchor_off = None
            return
        xp = self.xp
        ri = xp.asarray(np.asarray(ref_idx, dtype=np.int64))
        P = self.params_ref_all[ri]
        ll_sig = xp.asarray(self.get_ll(P, data_index=ri), dtype=float).ravel()
        sl = xp.asarray(np.asarray(slots, dtype=np.int64))
        # SIGHET_ANCHOR_ENGINE (else the engine's anchor_engine): chunked (default) or
        # lookup -- the attached lookup
        # scorer, ~10x cheaper than chunked per reference, exact to the table
        # (h_h ~1e-7 relative): once the reference itself comes from the table the
        # chunked anchor is the largest remaining setup cost
        a_eng = (os.environ.get("SIGHET_ANCHOR_ENGINE")
                 or getattr(self, "_anchor_engine", None) or "chunked").lower()
        if a_eng not in ("chunked", "lookup"):
            raise ValueError(f"SIGHET_ANCHOR_ENGINE={a_eng!r}: chunked or lookup.")
        if a_eng == "lookup" and getattr(self, "_ref_lookup", None) is None:
            raise RuntimeError("SIGHET_ANCHOR_ENGINE=lookup needs an attached lookup table.")
        exact = self._ref_lookup if a_eng == "lookup" else self.chunked
        if a_eng == "lookup":
            exact.d_d = self.d_d          # same -d_d / 2 as ll_sig: it cancels exactly
        ll_ex = xp.asarray(exact.get_ll_wdm(P, buffer_aca, data_index=sl,
                                            noise_index=sl), dtype=float).ravel()
        n_ref = int(self.params_ref_all.shape[0])
        if self._anchor_off is None or int(self._anchor_off.shape[0]) != n_ref:
            self._anchor_off = xp.zeros(n_ref, dtype=float)
        self._anchor_off[ri] = ll_ex - ll_sig

    def clear_in_model(self) -> None:
        """Deactivate the in-model reference and release the block's coefficient stash.

        Afterwards :meth:`get_ll_wdm` routes back to the chunked delegate (RJ / removal /
        any out-of-block scoring) and :meth:`get_ll` raises until the next
        :meth:`setup_in_model`. Called after every repeat block (through
        :meth:`gbgpu.gb_likelihood.WDMBandLikelihoodEngine.clear_in_model`). The F-stat
        stash of :meth:`setup_fstat_references` is not touched.

        The release matters as much as the routing. The stash is the run's
        single largest transient (seven per-reference coefficient arrays,
        complex128), and ``clear_in_model`` is called after EVERY repeat
        block, so holding it until the next ``setup_in_model`` reassigns the
        attributes kept it resident across the whole rest of the iteration
        AND briefly doubled the peak at the next build (new arrays allocated
        before the old references dropped). Measured context: dev0 peaked at
        87.2 / 95.8 GB in the live 1-year run and OOMed 1.5 GB above that.

        Scoped to the band-engine in-model stash: the standalone
        ``__init__`` construction builds its own single-reference stash into
        the same attributes and never marks it in-model, so a clear on such
        an object leaves it alone.
        """
        was_active = getattr(self, "_in_model", None) is not None
        self._in_model = None
        self._slot_to_ref = None
        self._slot_to_ref_xp = None
        self._anchor_off = None
        self.c0_mask_all = None
        if not was_active:
            return
        # Drop the block's coefficient stash. get_ll_wdm already routes to
        # the chunked delegate while ``_in_model`` is None, and get_ll
        # raises on a released stash rather than reading a stale one.
        self.c0_sparse_all = None
        self.A0_all = None
        self.A1_all = None
        self.B0_all = None
        self.B1_all = None
        self.B0nc_all = None
        self.B1nc_all = None
        self.params_ref_all = None
        self._stash_W = None
        self._stash_w_lo = None
        self._stash_windowed = None
        self._stash_collapsed = False
        self._stash_layout = "full"
        self._stash_c1 = False

    # ------------------------------------------------------------------
    # F-stat against SHARED references (search / grid-fit path).
    #
    # ``setup_fstat_references`` builds a COMPACT per-reference stash
    # (make_reference windows + bin-fold + |c0| row-floor mask) against ONE
    # residual slab of a wdm_holder; ``get_fstat_ll_wdm`` then scores any
    # candidate batch through the ``gb_signal_het_fstat_get_ll`` kernel --
    # the same ``(N (n,4), M_upper (n,10))`` contract as the chunked
    # ``GBWDMComputations.get_fstat_ll_wdm``, so ``compute_fstat`` /
    # ``fstat_maximized_extrinsics`` consume either interchangeably.
    #
    # This stash is SEPARATE from the in-model stash (setup_in_model /
    # get_ll): the two paths coexist and neither clobbers the other.
    # ------------------------------------------------------------------

    _fstat = None

    def _clamp_n_sparse_fd_for_device(self) -> int:
        """Clamp ``self._g['n_sparse_fd']`` to what THIS device can launch.

        The reference build runs the FD-wave producer
        (``gb_run_fd_wave_tdi``), whose whole per-source working set lives
        in dynamic shared memory on CUDA — an oversized ``n_sparse_fd``
        dies as a bare ``GPUassert: invalid argument`` at the launch.
        Mirrors the synthetic-injection guard
        (``lisatools...injections._resolve_synth_n_sparse``): ``n_sparse_fd``
        is halved (not below 64) until it fits ``MaxSharedMemoryPerBlockOptin`` via the
        wrap's own ``get_fd_buffer_size`` (direct-path size; the spline
        arena is smaller at the build's ``n_cp`` in practice), so a power-of-two
        request stays a power of two. CPU is
        unbounded (heap). The clamped value is written back to ``self._g``
        so every consumer (window extents, make_reference calls) agrees.

        Returns:
            int: The (possibly clamped) ``n_sparse_fd``.
        """
        g = self._g
        n = int(g["n_sparse_fd"])
        if not getattr(self.backend, "uses_cupy", False):
            return n
        try:
            import cupy as _cp

            attrs = _cp.cuda.Device().attributes
            limit = attrs.get("MaxSharedMemoryPerBlockOptin") or attrs.get(
                "MaxSharedMemoryPerBlock"
            )
        except Exception:
            return n
        if not limit:
            return n
        n_fit = n
        while n_fit > 64 and self.tdi_wrap.get_fd_buffer_size(n_fit, 3) > int(limit):
            n_fit //= 2
        if n_fit != n:
            logger.warning(
                "sig-het reference build: n_sparse_fd %d needs %.0f KB of "
                "shared memory against this device's %.0f KB/block; "
                "clamped to %d (largest fitting power of two).",
                n, self.tdi_wrap.get_fd_buffer_size(n, 3) / 1024,
                int(limit) / 1024, n_fit,
            )
            g["n_sparse_fd"] = n_fit
        return n_fit

    def _device_shared_limit(self):
        """CURRENT device's max opt-in shared memory per block (bytes), or
        ``None`` on CPU / when the query is unavailable. Queried per call --
        never cached on the instance -- because the comp may be scored under
        different ``device_context``s (multi-GPU replicas)."""
        if not getattr(self.backend, "uses_cupy", False):
            return None
        try:
            import cupy as _cp

            attrs = _cp.cuda.Device().attributes
            limit = attrs.get("MaxSharedMemoryPerBlockOptin") or attrs.get(
                "MaxSharedMemoryPerBlock"
            )
        except Exception:
            return None
        return int(limit) if limit else None

    def _fstat_kernel_budget(self, fstat_mode):
        """(shared_bytes, parts dict) for the fstat scorer at this comp's
        resolved knobs -- the Python mirror of the C++ wrap's request."""
        g = self._g
        n_nodes = self._resolve_v3_nodes(None, None)
        n_knots = int(g.get("v4_knots", 0))
        band_len = 2 * int(g.get("v4_band", 0))
        n_stages = 4 if int(fstat_mode) == 1 else 2
        need = _sighet_fstat_shared_bytes(
            n_nodes, n_knots, 3, int(g["m_half"]), int(g["N_sparse_t"]),
            band_len, n_stages)
        return need, dict(n_nodes=n_nodes, n_knots=n_knots,
                          band_len=band_len, n_stages=n_stages)

    def _check_fstat_shared_for_device(self, fstat_mode) -> None:
        """FAIL AT SETUP TIME when the sig-het F-stat scorer's shared-memory
        request cannot fit the current device -- with the max supported
        ``SIGHET_NT_LAYER`` in the message -- instead of the bare mid-run
        ``GPUassert: invalid argument`` the SIGHET_NT_LAYER=135 gate died
        with (2026-08-12).

        Unlike :meth:`_clamp_n_sparse_fd_for_device` this does NOT silently
        coarsen: ``N_sparse_t`` is an ACCURACY prescription (the 2-yr
        battery's ~510-point ruling), so degrading it quietly would
        invalidate the run's error budget. The C++ wrap re-validates with
        the exact static-shared size before every launch, so this check is
        the friendly front door, not the only guard. No-op on CPU (heap).

        Args:
            fstat_mode (int): 0 (2 node stages) or 1 (4 stages).

        Raises:
            ValueError: The request exceeds the device limit minus
                ``_SIGHET_STATIC_SHARED_RESERVE``; the message names the largest
                ``SIGHET_NT_LAYER`` that fits.
        """
        limit = self._device_shared_limit()
        if limit is None:
            return
        budget = int(limit) - _SIGHET_STATIC_SHARED_RESERVE
        need, parts = self._fstat_kernel_budget(fstat_mode)
        if need <= budget:
            return
        g = self._g
        # Invert the budget for the largest N_sparse_t that fits, then map
        # it to the largest divisor-of-Nt nt_layer at or under it (the knob
        # is snapped to a divisor of Nt, and N_sparse_t = Nt_active // stride
        # with stride = Nt // nt_layer).
        Nt, Nt_active = int(g["Nt"]), int(g["Nt_active"])
        max_nsp = 0
        for n in range(int(g["N_sparse_t"]), 0, -1):
            if _sighet_fstat_shared_bytes(
                    parts["n_nodes"], parts["n_knots"], 3, int(g["m_half"]),
                    n, parts["band_len"], parts["n_stages"]) <= budget:
                max_nsp = n
                break
        best_layer = 0
        for d in range(2, Nt + 1):
            if Nt % d:
                continue
            if Nt_active // (Nt // d) <= max_nsp:
                best_layer = d
        raise ValueError(
            f"sig-het F-stat scorer: N_sparse_t={g['N_sparse_t']} "
            f"(nt_layer={g['nt_layer']}) needs {need} B of shared memory "
            f"per block (n_stages={parts['n_stages']} at "
            f"fstat_mode={int(fstat_mode)}, n_nodes={parts['n_nodes']}, "
            f"n_knots={parts['n_knots']}, band_len={parts['band_len']}, "
            f"m_half={g['m_half']}) against this device's {int(limit)} B "
            f"opt-in limit (minus a {_SIGHET_STATIC_SHARED_RESERVE} B "
            f"static-shared reserve). Max supported on this device: "
            f"N_sparse_t={max_nsp}, i.e. SIGHET_NT_LAYER={best_layer} "
            f"(largest divisor of Nt={Nt} that fits). Lower "
            f"SIGHET_NT_LAYER, or use fstat_mode=0 if this was mode 1.")

    def setup_fstat_references(self, params_ref_phys, wdm_holder,
                               data_index=0, noise_index=None,
                               assert_max_df0=None) -> int:
        """Build the shared F-stat heterodyne references.

        ``params_ref_phys`` (n_refs, 9): reference rows. Only the INTRINSIC
        columns (f0, fdot, fddot, lam, beta) are honored -- the extrinsics
        are FORCED to the CIRCULAR reference frame ``(A, iota, psi, phi0) =
        (2, 0, 0, 0)``. Two ratio-conditioning requirements drive this (the
        F-stat itself is exactly invariant to the reference's
        amplitude/extrinsics -- the ratio carries 1/h_ref, the stash
        carries h_ref, the product cancels):

        * **Amplitude scale**: a physical reference amplitude ~1e-22
          against the A=2 basis filters would put the node-ratio dlnA at
          ~50, past the kernel's +-30 extraction-artefact clamp -> silent
          corruption. A=2 keeps dlnA at antenna-pattern scale (O(1)).
        * **Polarization**: the basis filters are LINEARLY polarized
          (iota=pi/2), so their envelopes have deep antenna-pattern nulls.
          A linearly-polarized reference would null at DIFFERENT times than
          the psi-rotated filters, forcing the ratio through POLES no
          bounded smooth fit can represent (measured: up to ~3e-2 relative
          error on the psi=pi/4 Gram diagonal). The circular reference's
          envelope ~ sqrt(xi_p^2 + xi_c^2) is essentially null-free, so
          every filter ratio has zeros (benign, floored) but no poles.

        ``wdm_holder``: anything exposing ``linear_data_arr[0]`` /
        ``linear_psd_arr[0]`` in the full-band per-slab layout
        ``(n_slabs, nch, Nf_active, Nt_active)`` /
        ``(n_slabs, nch, nch, Nf_active, Nt_active)``. ``data_index`` /
        ``noise_index`` are SCALAR slab picks (the F-stat scores every
        candidate against one walker's residual). Only the REAL part of the
        residual enters the real-projection fold.

        ``assert_max_df0``: optional hard cap on ``|f0_candidate - f0_ref|``
        enforced by every subsequent :meth:`get_fstat_ll_wdm` call. The
        fixed-knot resample is violently non-monotonic past its knot-Nyquist
        envelope (measured), so grid-fit consumers must set this to the
        measured margin (see
        ``lisatools.sampling.fstat_gridfit.sighet_fstat_ref_margin_hz``).

        The references are built with the carrier reference and the sym Gram fold when
        ``SIGHET_FSTAT_CARRIER`` is on (default) and the inverse covariance is
        channel-pair symmetric, else with the per-channel Re/Im build and the full fold.
        The stash is compact (carrier-centred windows) and replaces any previous F-stat
        stash; the in-model stash is not touched. Called by LAT
        ``lisatools.sampling.fstat_gridfit.build_sighet_call_fstat`` (routed by ``gbbands``
        ``route_sighet_fstat``; ``FSTAT_USE_SIGHET=1``, default on).

        Args:
            params_ref_phys (xp.ndarray): ``(n_refs, 9)`` reference rows (copied).
            wdm_holder (AnalysisContainerArray): The holder described above.
            data_index (int, optional): Residual slab. Default ``0``.
            noise_index (int, optional): Inverse-covariance slab; ``None`` = ``data_index``.
                With ``psd_row_index`` on the holder it is mapped through that array.
                Default ``None``.
            assert_max_df0 (float, optional): ``|f0 - f0_ref|`` cap [Hz]. Default ``None``
                (no cap).

        Returns:
            int: The number of references built.

        Raises:
            RuntimeError: The engine has no ``v4_knots`` (the F-stat needs the fixed-knot
                scorer).
            ValueError: The F-stat kernel's shared memory does not fit the current CUDA
                device at the resolved ``nt_layer`` (``GB_SIGHET_FSTAT_MODE`` mode).
            NotImplementedError: ``linear_psd_arr[0]`` is not an XYZ ``3 x 3`` layout.
        """
        g = self._g
        self._clamp_n_sparse_fd_for_device()
        nch = 3
        xp = self.xp
        if not g.get("v4_knots", 0):
            raise RuntimeError(
                "the sig-het F-stat path runs through the fixed-knot (v4/v5)"
                " machinery; construct this comp with v4_knots > 0 "
                "(for_band_engine(..., v4_knots=128, v4_band=16)).")
        # SETUP-TIME device budget gate for the scorer this stash feeds
        # (both modes: 0 is the production default, 1 the recombination
        # self-check a run may flip on via GB_SIGHET_FSTAT_MODE) -- an
        # actionable ValueError here beats a mid-sweep GPUassert.
        self._check_fstat_shared_for_device(
            int(os.environ.get("GB_SIGHET_FSTAT_MODE", "0")))
        refs = xp.array(xp.asarray(params_ref_phys), dtype=float,
                        copy=True).reshape(-1, 9)
        n = refs.shape[0]
        # Circular-reference-frame overrides (see the docstring). GB
        # convention: [A, f0, fdot, fddot, phi0, iota, psi, lam, beta].
        refs[:, 0] = 2.0
        refs[:, 4] = 0.0
        refs[:, 5] = 0.0          # iota=0: null-free envelope -> no ratio poles
        refs[:, 6] = 0.0

        # ---- carrier-centered compact windows (exact; c0 is identically
        # ---- zero outside the make_reference write extent) ---------------
        half_ext = (int(math.ceil(g["n_sparse_fd"] / g["Nt"])) + 1
                    + _SIGHET_WINDOW_MARGIN)
        W = min(2 * half_ext + 1, g["Nf_active"])
        f0_host = np.asarray(refs[:, 1].get() if hasattr(refs, "get")
                             else refs[:, 1])
        m_carrier = np.floor(f0_host / g["layer_df"]).astype(int)
        w_lo_host = np.clip(m_carrier - g["ind_min_f"] - half_ext,
                            0, g["Nf_active"] - W).astype(np.int32)
        w_lo = xp.ascontiguousarray(xp.asarray(w_lo_host, dtype=xp.int32))
        layers = xp.asarray(w_lo_host)[:, None] + xp.arange(W)[None, :]

        # ---- data-side windows from the holder's slabs --------------------
        di = int(data_index)
        ni = di if noise_index is None else int(noise_index)
        # Shared-psd MIRROR: a holder exposing ``psd_row_index`` keeps the
        # parent's per-walker full-band invC plane in ``linear_psd_arr[0]``;
        # the slot's row is the map entry (full-band layout on both sides,
        # so only the row pick changes).
        _psd_rows = getattr(wdm_holder, "psd_row_index", None)
        if _psd_rows is not None:
            _pr = _psd_rows.get() if hasattr(_psd_rows, "get") else _psd_rows
            ni = int(np.asarray(_pr)[ni])
        res_full = xp.asarray(wdm_holder.linear_data_arr[0]).reshape(
            -1, nch, g["Nf_active"], g["Nt_active"])[di]
        psd_flat = xp.asarray(wdm_holder.linear_psd_arr[0])
        _cell = nch * nch * g["Nf_active"] * g["Nt_active"]
        if (psd_flat.size // _cell) * _cell != psd_flat.size:
            raise NotImplementedError(
                "sig-het F-stat setup currently supports the XYZ "
                "cross-channel inverse covariance layout only.")
        invC_full = psd_flat.reshape(
            -1, nch, nch, g["Nf_active"], g["Nt_active"])[ni]
        ch = xp.arange(nch)
        res_w = res_full[ch[None, :, None], layers[:, None, :], :]
        invC_w = invC_full[ch[None, :, None, None], ch[None, None, :, None],
                           layers[:, None, None, :], :]

        # ---- CARRIER reference + SYM fold (SIGHET_FSTAT_CARRIER, default on) --
        # The log-polar per-channel filter ratio against a circular reference
        # breaks the low-f X+Y+Z null exactly like the pre-carrier v5 ratio
        # did: measured on the unequal-arm production noise (180 d, SNR 30), F
        # was low by 70 % / 38 % at 0.6 mHz, 14-34 % at 1.25 mHz, 1.5-4.5 % at
        # 2.3 mHz (the M Gram up to 200 % off). The carrier path builds the
        # reference as the common carrier only (one channel + the c1 packet
        # moment, gb_signal_het_make_reference_carrier), the kernel's filter
        # ratio is the filter's own demodulated envelope (Re / Im), and the
        # Gram folds with the SYM moments (second moment + c1). Needs a
        # channel-symmetric invC (any noise model); otherwise the legacy path.
        fs_carrier = (os.environ.get("SIGHET_FSTAT_CARRIER", "1") != "0"
                      and _invc_pair_symmetric(invC_w, xp))
        if fs_carrier and getattr(self, "_window_dj_arr", None) is None:
            self._window_dj_arr = _window_dj(self.window_full, xp)
        nch_ref = 1 if fs_carrier else nch
        cp_code = (-(int(g["n_cp_build"]) + _SIGHET_CARRIER)
                   if (fs_carrier and int(g["n_cp_build"]) > 1) else _n_cp_kernel_arg(g))

        # ---- compact reference c0 + bin-fold, CHUNKED TOGETHER -------------
        # Same dense-transient chunking as setup_in_model (user ruling
        # 2026-09-09): the dense c0 is needed only between make_reference and
        # the fold, so it is built one chunk at a time under the same
        # GB_SIGHET_FOLD_MAX_BYTES budget (now counting the dense c0 next to
        # the Ec + En intermediates). Matters more here than in-model: the
        # 1-yr grid fit hands in 10,495 peaks against a 2048-slot buffer, so
        # a full-batch dense c0 was the largest single allocation of the
        # epoch-0 phase that OOMed jobs 443/446. Bit-identical: per-row math
        # is independent across references. Dense buffer allocated once at
        # chunk size and reused; a final partial chunk gets an exact-size
        # buffer so the kernel never takes a strided view as an output.
        c0_sparse_w = xp.zeros((n, nch, W, g["N_sparse_t"]),
                               dtype=xp.complex128)
        per_src_bytes = (2 * nch * nch * W * g["Nt_active"] * 16    # Ec + En
                         + 2 * nch * W * g["Nt_active"] * 16)        # dense c0 (+ c1)
        chunk = max(1, min(n, _SIGHET_FOLD_MAX_BYTES
                           // max(per_src_bytes, 1)))
        c0_dense_buf = xp.zeros((chunk, nch_ref, W, g["Nt_active"]),
                                dtype=xp.complex128)
        c0_dense_w = None   # bound even if n == 0, so the del below is safe
        folds = []
        for s in range(0, n, chunk):
            k = min(chunk, n - s)
            if k == chunk:
                c0_dense_w = c0_dense_buf
                c0_dense_w[...] = 0.0
            else:
                c0_dense_w = xp.zeros((k, nch_ref, W, g["Nt_active"]),
                                      dtype=xp.complex128)
            c0_sparse_chunk = xp.zeros((k, nch_ref, W, g["N_sparse_t"]),
                                       dtype=xp.complex128)
            args = (self.n_sparse_local,
                    xp.ascontiguousarray(w_lo[s:s + k]),
                    xp.ascontiguousarray(refs[s:s + k]), k, 9, 1, 2,
                    g["Nf"], g["Nt"], W, g["Nt_active"],
                    g["nt_layer"], g["N_sparse_t"], g["stride"],
                    g["ind_min_t"], g["ind_min_f"],
                    g["layer_df"], g["dt"], g["Tobs"], g["t0"],
                    3, g["n_sparse_fd"], g["tukey_alpha"], cp_code)
            if fs_carrier:
                c1_dense_w = xp.zeros_like(c0_dense_w)
                self.cpp.gb_signal_het_make_reference_carrier(
                    self.tdi_wrap, c0_sparse_chunk, c0_dense_w, c1_dense_w,
                    self.window_full, self._window_dj_arr, *args)
                c1_dense_w *= _c1_scale(g["Nt"])
                folds.append(_collapsed_carrier_fold(
                    res_w[s:s + k], c0_dense_w, invC_w[s:s + k],
                    self.n_sparse_local, g["stride"], g["Nt_active"],
                    c1_dense=c1_dense_w, layout="sym"))
            else:
                self.cpp.gb_signal_het_make_reference(
                    self.tdi_wrap, c0_sparse_chunk, c0_dense_w,
                    self.window_full, *args)
                folds.append(bin_fold_real(
                    res_w[s:s + k], c0_dense_w, invC_w[s:s + k],
                    self.n_sparse_local, g["stride"], g["Nt_active"],
                    tdi_type="XYZ"))
            c0_sparse_w[s:s + k] = c0_sparse_chunk     # broadcasts a 1-channel build
        del c0_dense_buf, c0_dense_w
        if len(folds) == 1:
            A0s, A1s, B0s, B1s, B0ncs, B1ncs = folds[0]
        else:
            A0s, A1s, B0s, B1s, B0ncs, B1ncs = [
                xp.concatenate(parts, axis=0) for parts in zip(*folds)
            ]

        # NO full-band expansion: the fstat kernel reads the compact slabs
        # directly through (W_slab, w_lo_arr). The mask is row-local, so it
        # builds straight from the compact c0.
        c0_mask = _c0_row_mask_bits(c0_sparse_w, xp)

        # nearest-reference bucketing support (f0-sorted view + inverse map)
        order = np.argsort(f0_host)
        self._fstat = dict(
            A0=xp.ascontiguousarray(A0s), A1=xp.ascontiguousarray(A1s),
            B0=xp.ascontiguousarray(B0s), B1=xp.ascontiguousarray(B1s),
            B0nc=xp.ascontiguousarray(B0ncs),
            B1nc=xp.ascontiguousarray(B1ncs),
            mask=xp.ascontiguousarray(c0_mask),
            refs=xp.ascontiguousarray(refs),
            w_lo=w_lo, W=int(W), n=int(n),
            f0_sorted=xp.asarray(f0_host[order]),
            order=xp.asarray(order),
            max_df0=(None if assert_max_df0 is None
                     else float(assert_max_df0)),
            carrier=bool(fs_carrier),
        )
        return n

    def clear_fstat_references(self) -> None:
        """Release the F-stat reference stash of :meth:`setup_fstat_references`."""
        self._fstat = None

    def get_fstat_ll_wdm(self, params, wdm_holder=None, data_index=None,
                         noise_index=None, fstat_mode=None, **kwargs):
        """Sig-het F-stat: ``(N (num_bin, 4), M_upper (num_bin, 10))``.

        Drop-in signature match for the chunked
        ``GBWDMComputations.get_fstat_ll_wdm`` with two deltas, both
        documented: ``wdm_holder`` is IGNORED (the data side is already
        folded into the reference stash built by
        :meth:`setup_fstat_references` -- which must have been called, and
        against the residual the caller means); and ``data_index`` selects
        the REFERENCE for each candidate, not a holder slab (default:
        nearest reference in f0).

        ``fstat_mode``: 0 (default; env ``GB_SIGHET_FSTAT_MODE``) evaluates
        2 node stages (one per basis psi) and recovers all 4 filters by the
        exact phi0 phase rotation; 1 evaluates 4 independent stages (the
        recombination self-check / fallback).

        Args:
            params (xp.ndarray): ``(num_bin, 9)`` (or one length-9 row) candidate
                parameters; only the intrinsic columns matter to the F-statistic.
            wdm_holder (object, optional): Ignored. Default ``None``.
            data_index (array-like, optional): ``(num_bin,)`` stash reference of each
                candidate. Default ``None`` = nearest reference in ``f0``.
            noise_index (object, optional): Ignored. Default ``None``.
            fstat_mode (int, optional): 0 or 1 (see above); ``None`` reads
                ``GB_SIGHET_FSTAT_MODE`` (default 0). Default ``None``.
            **kwargs: Ignored (signature parity with the chunked method).

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(N, M_upper)``, float64 ``(num_bin, 4)`` and
            ``(num_bin, 10)``: the four F-stat filter projections and the upper triangle of
            their 4 x 4 Gram matrix, as consumed by
            :func:`lisatools.sampling.fstat_proposal.compute_fstat` /
            :func:`~lisatools.sampling.fstat_proposal.fstat_maximized_extrinsics`. Also
            stored on ``N_arr`` / ``M_mat``.

        Raises:
            RuntimeError: No F-stat stash is active, or a candidate is farther than
                ``assert_max_df0`` from its reference.
            ValueError: The kernel's shared memory does not fit the device in this mode.
        """
        fs = self._fstat
        if fs is None:
            raise RuntimeError(
                "sig-het get_fstat_ll_wdm needs an active reference stash; "
                "call setup_fstat_references first.")
        xp = self.xp
        g = self._g
        x = xp.ascontiguousarray(
            xp.atleast_2d(xp.asarray(params, dtype=float)))
        num_bin = x.shape[0]

        if data_index is None:
            # nearest reference in f0 (device-side; refs need not be sorted)
            if fs["n"] == 1:
                di = xp.zeros(num_bin, dtype=xp.int32)
            else:
                f0s = fs["f0_sorted"]
                pos = xp.clip(xp.searchsorted(f0s, x[:, 1]), 1, fs["n"] - 1)
                left = f0s[pos - 1]
                right = f0s[pos]
                k = xp.where((x[:, 1] - left) > (right - x[:, 1]),
                             pos, pos - 1)
                di = fs["order"][k].astype(xp.int32)
            di = xp.ascontiguousarray(di)
        else:
            di = xp.ascontiguousarray(
                xp.asarray(data_index, dtype=xp.int32))

        if fs["max_df0"] is not None:
            # HARD gate: the fixed-knot resample is violently non-monotonic
            # past its knot-Nyquist envelope -- never trust a lucky point.
            df0 = xp.abs(x[:, 1] - fs["refs"][di.astype(int), 1])
            worst = float(df0.max()) if num_bin else 0.0
            if worst > fs["max_df0"]:
                raise RuntimeError(
                    f"sig-het F-stat: candidate displaced {worst:.3e} Hz "
                    f"from its reference, beyond the asserted margin "
                    f"{fs['max_df0']:.3e} Hz. Rebuild references with "
                    "tighter spacing (or bucket candidates correctly).")

        if self._v4_band_arrays is None:
            self._v4_band_arrays = self._make_v4_band_arrays()
        band_w, band_j0, band_len = self._v4_band_arrays

        mode = (int(os.environ.get("GB_SIGHET_FSTAT_MODE", "0"))
                if fstat_mode is None else int(fstat_mode))
        # Re-gate with the ACTUAL mode (mode 1 doubles the node-stage slabs;
        # a caller-passed mode can differ from the env default checked at
        # setup). Pure integer arithmetic -- negligible per-batch cost.
        self._check_fstat_shared_for_device(mode)
        # carrier reference + SYM fold (setup_fstat_references): kernel bits
        kmode = mode | ((_FSTAT_CARRIER | _FSTAT_SYM) if fs.get("carrier") else 0)
        N_out = xp.zeros((num_bin, 4), dtype=xp.float64)
        M_out = xp.zeros((num_bin, 10), dtype=xp.float64)
        self.cpp.gb_signal_het_fstat_get_ll(
            self.tdi_wrap, N_out.reshape(-1), M_out.reshape(-1),
            fs["mask"],
            fs["A0"], fs["A1"], fs["B0"], fs["B1"],
            fs["B0nc"], fs["B1nc"],
            self.n_sparse_local,
            band_w, band_j0, band_len,
            x, fs["refs"], di, fs["w_lo"],
            num_bin, fs["n"],
            self._resolve_v3_nodes(x, di), int(g["v4_knots"]),
            9, 1, 2,
            g["Nf"], g["Nt"], g["Nf_active"], fs["W"], g["Nt_active"],
            g["nt_layer"], g["N_sparse_t"], g["stride"],
            g["ind_min_t"], g["ind_min_f"], g["m_half"],
            g["layer_df"], g["dt"], g["Tobs"], g["t0"],
            3, 0, 1,                      # XYZ, project_real=1
            kmode)
        self.N_arr = N_out
        self.M_mat = M_out
        return N_out, M_out

    # ---- band-engine surface (chunked delegate + in-model routing) -------

    def fill_global_wdm(self, *args, **kwargs):
        """Add / remove templates through the chunked delegate (always exact).

        The delegate writes into ``templates`` in place and returns ``None``.

        Args:
            *args: Forwarded to :meth:`gbgpu.gbcomps.GBWDMComputations.fill_global_wdm`
                (``params, templates``).
            **kwargs: Forwarded likewise (``data_index``, ``factors``, ``band_slab_Nf``,
                ``slab_min_f``, ...).
        """
        return self.chunked.fill_global_wdm(*args, **kwargs)

    def get_swap_ll_wdm(self, *args, **kwargs):
        """Swap inner products through the chunked delegate.

        Always the exact chunked score, also while an in-model reference is active (the
        sig-het stash is not used for swaps). No caller on the 9mo / 12mo runs: the only
        LAT path here is the ``GB_ORTHO_CHECK`` diagnostic (``0`` on the launchers); the
        psd-mirror parity check scores the chunked delegate directly.

        Args:
            *args: Forwarded to :meth:`gbgpu.gbcomps.GBWDMComputations.get_swap_ll_wdm`
                (``params_add, params_remove, wdm_holder``).
            **kwargs: Forwarded likewise (``data_index``, ``noise_index``, ...).

        Returns:
            tuple: The delegate's seven outputs ``(like_add, like_remove, d_h_add,
            d_h_remove, add_add, remove_remove, add_remove)``.
        """
        return self.chunked.get_swap_ll_wdm(*args, **kwargs)

    def get_ll_grad_wdm(self, *args, **kwargs):
        """Likelihood gradient through the chunked delegate.

        :meth:`lisatools.chunked_het.WDMComputationsBase.get_ll_grad_wdm` dispatches to the
        backend's ``gb_wdm_het_get_ll_grad``, which the GBGPU C++ backends do not bind, so
        this raises on CPU / CUDA. No production caller.

        Args:
            *args: Forwarded to the delegate.
            **kwargs: Forwarded to the delegate.

        Returns:
            xp.ndarray: ``(num_bin, nparams)`` gradient (where implemented).
        """
        return self.chunked.get_ll_grad_wdm(*args, **kwargs)

    # Raises today; kept for the gradient move. See docs/source/general/todos.rst
    def hessian_wdm(self, *args, **kwargs):
        """Forward to the delegate's ``hessian_wdm`` (which does not exist on the chunked comps)."""
        return self.chunked.hessian_wdm(*args, **kwargs)

    #: ``SIGHET_INFOMAT_ENGINE`` values: unset / empty / ``default`` (the routes below)
    #: or ``lookup``.
    _INFOMAT_ENGINES = ("", "default", "lookup")

    def information_matrix(self, params, wdm_holder, inds=None, param_eps=None,
                           noise_index=None, data_index=None, **kwargs):
        """Per-source information matrix in raw physical parameters; three routes.

        1. ``SIGHET_INFOMAT_ENGINE=lookup``: the lookup Fisher / Gram matrix
           ``<dh_a|dh_b>``
           (:meth:`gbgpu.gblookupcomputations.GBLookupComputations.information_matrix`:
           2 lookup fills per parameter per source, Tobs-scaled
           steps, ~1e-4 of the exact-template Gram). Reference-free: no in-model block
           is needed and ``data_index`` is ignored, so it also serves slot-less callers
           (LAT ``GB_CHOL_CACHE`` refreshes every alive source in one batch). Needs the
           attached lookup table (``for_band_engine(lookup_table=...)`` /
           :meth:`attach_lookup_reference`; in the LAT fit, ``SIGHET_REF_BUILD=lookup``)
           and raises without it. ``kwargs`` are forwarded (the chunked swap knobs are
           ignored there, ``convert_to_ra_dec=True`` is refused).
        2. ``SIGHET_INFOMAT=1`` with an active in-model block and explicit
           ``data_index`` (the per-source BUFFER SLOTS): second differences of THIS
           object's in-model ln L
           (:func:`lisatools.info_matrix_ll.information_matrix_from_ll`), reusing the
           block reference ``setup_in_model`` built -- one fast candidate score per
           evaluation instead of a chunked swap launch. Cost target: per 120-source
           block, ~163 evaluations / source at sig-het speed is ~0.3 s against ~2.3 s
           of repeats (~13 %); the chunked route is ~5.6 s (~250 %).
        3. Otherwise the chunked delegate's swap-kernel Gram matrix.

        Routes 2 and 3 default to the chunked delegate's step table (amp 1e-25,
        f0 2e-14 Hz, fdot 1e-21 Hz/s, fddot 1e-28, angles 1e-6 rad; route 2 times
        ``SIGHET_INFOMAT_EPS_SCALE``). Those f0 / fdot steps move the phase by only
        ~2e-8..2e-6 rad over 30 d - 6 months, and the differences are noise-dominated
        (measured on the ``tests/test_lookup_information_matrix.py`` fixture against
        the exact-template Gram: route 3 fdot-fdot diagonal 19x / negative at 30 d,
        0.94-1.22x at 6 months; route 2 f0 and fdot diagonals negative at 30 d - 6
        months, and with its 1e-6 rad angle steps the phi0 / lam / beta diagonals too
        at 6 months). Route 1 does not use that table; for routes 2 / 3 pass
        ``param_eps`` (e.g. ``GBLookupComputations.info_matrix_param_eps()``, 2.5e-3 of
        the exact Gram on route 2 at 6 months).

        The 9mo / 12mo runs take route 1 (``SIGHET_INFOMAT_ENGINE=lookup``,
        ``GB_CHOL_CACHE=1``; ``SIGHET_INFOMAT=1`` is then inert). LAT calls this through
        ``gbbands`` ``route_information_matrix``.

        Args:
            params (xp.ndarray): ``(n, 9)`` physical parameters.
            wdm_holder (AnalysisContainerArray): The band buffer (forwarded to the route's
                scorer).
            inds (list[int], optional): Parameter columns to include; ``None`` = all.
                Default ``None``.
            param_eps (array-like, optional): Per-parameter finite-difference steps; ``None``
                = the route's own table (see above). Default ``None``.
            noise_index (array-like, optional): Inverse-covariance rows (routes 1 and 3).
                Default ``None``.
            data_index (array-like, optional): ``(n,)`` buffer slots, one per row of
                ``params`` (route 2 only; required there). Default ``None``.
            **kwargs: Forwarded to the route-1 / route-3 implementation.

        Returns:
            xp.ndarray: ``(n, k, k)`` information matrices (``k = len(inds)``, or 9), in
            raw physical units, not projected to positive definite.

        Raises:
            ValueError: An unknown ``SIGHET_INFOMAT_ENGINE`` value, or (route 2)
                ``data_index`` with a different row count than ``params``.
            RuntimeError: Route 1 without an attached table; route 2 with a slot that has
                no in-model reference, with no step table, or with a misaligned batch.
        """
        from lisatools.info_matrix_ll import (
            infomat_knob, information_matrix_from_ll,
        )

        engine = os.environ.get("SIGHET_INFOMAT_ENGINE", "").strip().lower()
        if engine not in self._INFOMAT_ENGINES:
            raise ValueError(f"SIGHET_INFOMAT_ENGINE={engine!r}: unset / 'default' or "
                             "'lookup'.")
        if engine == "lookup":
            if getattr(self, "_ref_lookup", None) is None:
                raise RuntimeError(
                    "SIGHET_INFOMAT_ENGINE=lookup needs an attached lookup table "
                    "(for_band_engine(lookup_table=...) / attach_lookup_reference; in the "
                    "LAT fit SIGHET_REF_BUILD=lookup attaches it).")
            return self._ref_lookup.information_matrix(
                params, wdm_holder, inds=inds, param_eps=param_eps,
                noise_index=noise_index, **kwargs)

        # ``data_index`` here means BUFFER SLOT (get_ll_wdm maps it through
        # ``_slot_to_ref`` while an in-model reference is live), NOT the
        # walker. It must be supplied explicitly: falling back to
        # ``noise_index`` would silently reinterpret walker indices as slots
        # -- in range, so nothing raises, and the proposal covariance comes
        # out of the WRONG sources' references. Without it, take the
        # validated chunked path.
        if (not infomat_knob("SIGHET_INFOMAT", False)
                or not self._in_model
                or data_index is None):
            return self.chunked.information_matrix(
                params, wdm_holder, inds=inds, param_eps=param_eps,
                noise_index=noise_index, **kwargs)

        xp = self.xp
        p = xp.asarray(xp.atleast_2d(params))
        if param_eps is None:
            # The chunked delegate's GB-oriented per-parameter step table
            # (amp ~1e-25, f0 ~2e-14 Hz, ...). The old probe looked for a
            # ``default_param_eps`` attribute that does not exist, so it
            # silently fell to a UNIFORM 1e-7 -- ~1e15x too large for amp,
            # ~5e6x too large for f0: the "curvature" it measured was global
            # likelihood structure, not the local peak.
            if hasattr(self.chunked, "_info_matrix_param_eps"):
                param_eps = self.chunked._info_matrix_param_eps(
                    int(p.shape[1]), None)
            elif hasattr(self.chunked, "_default_param_eps"):
                param_eps = self.chunked._default_param_eps(int(p.shape[1]))
            else:
                raise RuntimeError(
                    "SIGHET_INFOMAT: no per-parameter eps table on the "
                    "chunked delegate and no explicit param_eps -- refusing "
                    "to guess a uniform step (a wrong step silently builds "
                    "wrong proposal covariances).")
        eps = xp.asarray(param_eps, dtype=xp.float64) * float(
            infomat_knob("SIGHET_INFOMAT_EPS_SCALE", 1.0))

        di = xp.asarray(data_index).reshape(-1)
        if int(di.shape[0]) != int(p.shape[0]):
            raise ValueError(
                f"SIGHET_INFOMAT: data_index has {int(di.shape[0])} rows but "
                f"params has {int(p.shape[0])} -- the caller must pass one "
                "buffer slot per source, sliced with the same rows as params "
                "(a full-length slot array against a row subset misindexes "
                "every source).")
        # Fail FAST (before ~1e2 kernel launches per source) if any slot has
        # no live reference in THIS comp's slot->ref map. This is the loud
        # tripwire for slot-space mismatches: the map is keyed in the same
        # slot space setup_in_model was fed (global buffer slots on a
        # single-shard buffer, INTRA-shard rows when a multi-shard router
        # partitioned them), so a caller passing ids from any other space --
        # e.g. global slots reaching a per-device replica keyed intra-shard
        # -- dies here instead of building covariances from the wrong
        # sources' references. (Collisions that land on a valid-but-wrong
        # reference cannot be detected at this layer; the router must
        # partition consistently -- see route_information_matrix.)
        slots_host = np.asarray(
            di.get() if hasattr(di, "get") else di, dtype=int)
        n_map = len(self._slot_to_ref)
        bad = (slots_host < 0) | (slots_host >= n_map)
        ok = ~bad
        if ok.any():
            bad[ok] = self._slot_to_ref[slots_host[ok]] < 0
        if bad.any():
            raise RuntimeError(
                f"SIGHET_INFOMAT: {int(bad.sum())}/{len(slots_host)} "
                "data_index slots have no in-model reference on this comp. "
                "Either setup_in_model was not run for them, or the caller "
                "passed slots in the wrong slot space (e.g. GLOBAL buffer "
                "slots to a per-device replica whose map is keyed by "
                "INTRA-shard rows).")

        def _call_ll(rows):
            # Rows are whole per-corner blocks of the SAME n sources
            # (information_matrix_from_ll aligns its batch boundaries to
            # multiples of n), so the slot array tiles with them exactly.
            if int(rows.shape[0]) % int(di.shape[0]) != 0:
                raise RuntimeError(
                    f"SIGHET_INFOMAT: batch of {int(rows.shape[0])} rows is "
                    f"not a multiple of the {int(di.shape[0])}-source block "
                    "-- the slot tiling would misalign sources and "
                    "references (information_matrix_from_ll must align its "
                    "batches to whole blocks).")
            reps = int(rows.shape[0] // di.shape[0])
            return self.get_ll_wdm(rows, wdm_holder,
                                   data_index=xp.tile(di, reps),
                                   noise_index=xp.tile(di, reps))

        # psd_project=False: this matrix is in RAW physical units, where the
        # per-parameter curvature scales span ~40 decades (amp ~ h_h/amp^2
        # vs angles ~ h_h) -- regularize's RELATIVE eigen-floor
        # (1e-10 * max_eig) would flatten every small-scale direction (f0,
        # fdot) into the floor, destroying exactly the curvature the
        # proposal needs. The chunked delegate returns unprojected too, and
        # the caller (_compute_proposal_cholesky) handles indefiniteness
        # itself with abs(evals) + a relative floor AFTER the Jacobian
        # rescale into the (well-conditioned) sampling basis.
        G = information_matrix_from_ll(
            _call_ll, p, xp=xp, param_eps=eps, inds=inds,
            one_sided=bool(infomat_knob("SIGHET_INFOMAT_ONESIDED", False)),
            psd_project=False,
        )

        if infomat_knob("SIGHET_INFOMAT_VALIDATE", False):
            ref = self.chunked.information_matrix(
                params, wdm_holder, inds=inds, param_eps=param_eps,
                noise_index=noise_index, **kwargs)
            num = xp.abs(G - ref)
            den = xp.maximum(xp.abs(ref), 1e-30)
            logger.warning(
                "[SIGHET_INFOMAT_VALIDATE] max reldiff %.3e | median %.3e "
                "| max|ref| %.3e", float(xp.max(num / den)),
                float(xp.median(num / den)), float(xp.max(xp.abs(ref))))
        return G

    def get_ll_wdm(self, params, wdm_holder, data_index=None,
                   noise_index=None, **kwargs):
        """Chunked-het scoring, EXCEPT while an in-model reference is active.

        While a reference is active (between :meth:`setup_in_model` and
        :meth:`clear_in_model`) candidates score through the sig-het kernel
        (:meth:`get_ll`) against the fixed reference of their buffer slot
        (``data_index`` maps slot -> ref), plus the reference's anchor offset; the holder
        and ``noise_index`` are not read (the data and noise are in the stash).
        Otherwise the call goes to the chunked delegate's
        :meth:`~gbgpu.gbcomps.GBWDMComputations.get_ll_wdm` unchanged. The band engine
        (:meth:`gbgpu.gb_likelihood.WDMBandLikelihoodEngine.get_ll`) calls this for every
        GB likelihood on the WDM path.

        Args:
            params (xp.ndarray): ``(N, 9)`` physical candidate parameters.
            wdm_holder (AnalysisContainerArray): The band buffer (delegate path only).
            data_index (xp.ndarray, optional): ``(N,)`` buffer slots. Required while a
                reference is active; on the delegate path forwarded as is. Default ``None``.
            noise_index (xp.ndarray, optional): ``(N,)`` inverse-covariance rows (delegate
                path only). Default ``None``.
            **kwargs: Forwarded to the delegate (delegate path only).

        Returns:
            xp.ndarray: ``(N,)`` float64 ``-0.5 * d_d + <d|h> - 0.5 * <h|h>``. Side effect:
            ``d_h_out``, ``h_h_out`` and ``d_h_im_out`` (phi0 + pi/2 quadrature of
            ``<d|h>``, or ``None`` from a delegate without it) are set; on the sig-het path
            ``h_h_out`` includes the anchor correction (``-2 * offset``).

        Raises:
            RuntimeError: A slot has no reference in the active block (raised after the
                kernel ran on a clamped index).
        """
        if self._in_model is None:
            ll = self.chunked.get_ll_wdm(
                params, wdm_holder, data_index=data_index,
                noise_index=noise_index, **kwargs)
            self.d_h_out = self.chunked.d_h_out
            self.h_h_out = self.chunked.h_h_out
            # Fused quadrature (comp-normalized by the delegate; None on
            # backends without the fused output, e.g. JAX -> the engine
            # mixin falls back to the two-call path).
            self.d_h_im_out = getattr(self.chunked, "d_h_im_out", None)
            return ll
        # Slot -> reference lookup stays ON DEVICE. The old path did
        # ``data_index.get()`` (a full D2H of the slot array, forcing a sync),
        # a numpy gather, then an H2D re-upload -- on EVERY repeat proposal.
        # The validity test would sync again.
        #
        # Instead: CLAMP to an in-range, non-negative reference so the kernel
        # can never read out of bounds, run it, and raise AFTERWARDS. The
        # kernel wrap already synchronizes, so by then the check is a single
        # scalar read off an idle stream rather than an extra round trip.
        xp = self.xp
        di = xp.asarray(data_index)
        n_slots = int(self._slot_to_ref_xp.shape[0])
        di_ok = xp.clip(di, 0, n_slots - 1)
        ref_raw = self._slot_to_ref_xp[di_ok]
        bad = (di != di_ok) | (ref_raw < 0)
        ref_idx = xp.where(bad, 0, ref_raw)
        # params stay on their resident device (cupy on the CUDA path).
        ll = self.get_ll(self.xp.asarray(params, dtype=float),
                         data_index=ref_idx)
        off = getattr(self, "_anchor_off", None)
        if off is not None:
            corr = off[ref_idx]
            ll = ll + corr
            self.last_h_h = self.last_h_h - 2.0 * corr
        if bool(bad.any()):
            raise RuntimeError(
                "sig-het in-model scoring hit a buffer slot with no "
                "reference; setup_in_model was not run for it.")
        self.d_h_out = self.last_d_h
        self.h_h_out = self.last_h_h
        self.d_h_im_out = self.last_d_h_im
        return ll

    def get_ll(self, params, data_index=None, phase_maximize=False):
        """Sig-het ln L of candidate ``params`` against the stash references.

        ``params`` is length-9 or ``(N, 9)``; ``data_index`` ``(N,)`` selects the stash
        reference of each row (default all-zero -> single reference). No anchor offset is
        applied here (:meth:`get_ll_wdm` adds it). The scorer is v5 / v4 / v3 / v2 by the
        engine's knobs (see the module docstring); the scorer actually taken is logged
        once per instance. Arrays stay on the backend's device.

        ``phase_maximize=True`` analytically maximises over the initial
        phase via the two-quadrature trick: ``d_h -> |d_h_0 + i d_h_90|`` with ``d_h_90``
        the ``<d|h>`` at ``phi0 + pi/2`` (physical column 4). By default (``GB_PHASE_MAX_FUSED``
        unset or ``1``) ``d_h_90`` is the fused quadrature of the same kernel call; with
        ``GB_PHASE_MAX_FUSED=0`` a second kernel call at the shifted phase supplies it.
        The maximising PHYSICAL phi0 shift is stashed on
        ``self.phase_angle`` (``None`` otherwise) and the un-maximised d_h on
        ``self.non_marg_d_h``. Same convention as
        ``gb_likelihood.TwoQuadraturePhaseMaxMixin``. On the global fit the band engine's
        mixin does the phase maximization, so this flag stays ``False`` there.

        Args:
            params (xp.ndarray): Candidate physical parameters, ``(9,)`` or ``(N, 9)``.
            data_index (xp.ndarray, optional): ``(N,)`` int stash rows. Default ``None``
                (all row 0).
            phase_maximize (bool, optional): See above. Default ``False``.

        Returns:
            xp.ndarray: ``(N,)`` float64 ``-0.5 * d_d + d_h - 0.5 * h_h``. Side effect:
            ``last_d_h``, ``last_h_h``, ``last_d_h_im`` (and ``phase_angle``,
            ``non_marg_d_h``) are set.

        Raises:
            RuntimeError: No coefficient stash (released by :meth:`clear_in_model`, or
                never built), or a v5 engine without the ``|c0|`` mask; a full-band-only
                scorer reading a compact stash.
        """
        xp = self.xp
        if phase_maximize:
            # FUSED: the quadrature d_h(phi0 + pi/2) rides out of the SAME
            # kernel call as Im of the complex accumulator (last_d_h_im),
            # so one call replaces the old second evaluation at the shifted
            # phase. h_h needs nothing: it comes from the same call.
            # GB_PHASE_MAX_FUSED=0 = the production rollback lever: run the
            # legacy explicit second call at phi0 + pi/2 instead.
            ll_0 = self.get_ll(params, data_index=data_index)
            d_h_0 = self.last_d_h
            if os.environ.get("GB_PHASE_MAX_FUSED", "1") != "0":
                d_h_90 = self.last_d_h_im  # comp-normalized, see _QUAD_SIGN
            else:
                d_h_0 = self.last_d_h.copy()
                h_h = self.last_h_h.copy()
                x_q = xp.atleast_2d(xp.array(xp.asarray(params), dtype=float,
                                             copy=True))
                x_q[:, 4] = x_q[:, 4] + np.pi / 2
                self.get_ll(x_q, data_index=data_index)
                d_h_90 = self.last_d_h.copy()
                self.last_h_h = h_h
            D = d_h_0 + 1j * d_h_90
            d_h_max = xp.abs(D)
            self.non_marg_d_h = d_h_0
            self.phase_angle = xp.arctan2(D.imag, D.real)
            self.last_d_h = d_h_max
            return ll_0 + (d_h_max - d_h_0)
        self.phase_angle = None
        # Arrays live on the run's device (cupy on CUDA): candidate params
        # are typically already device-resident, the coefficient stash always
        # is (built by setup_in_model), so a repeat-proposal call moves
        # nothing across the PCIe bus.
        x = xp.ascontiguousarray(xp.atleast_2d(xp.asarray(params, dtype=float)))
        N = x.shape[0]
        di = (xp.zeros(N, dtype=xp.int32) if data_index is None
              else xp.ascontiguousarray(xp.asarray(data_index, dtype=xp.int32)))
        d_h = xp.zeros(N, dtype=xp.float64)
        h_h = xp.zeros(N, dtype=xp.float64)
        d_h_im = xp.zeros(N, dtype=xp.float64)   # fused quadrature output
        if self.params_ref_all is None:
            # clear_in_model released the block's stash. Say so, rather than
            # dying on an AttributeError three frames down.
            raise RuntimeError(
                "sig-het get_ll has no coefficient stash: the in-model "
                "reference was released by clear_in_model (or never built). "
                "Call setup_in_model first; get_ll_wdm routes to the chunked "
                "delegate on its own while no reference is active.")
        num_data = int(self.params_ref_all.shape[0])
        g = self._g
        if g.get("v4_knots", 0) and self._v4_band_arrays is None:
            self._v4_band_arrays = self._make_v4_band_arrays()
        # Which scorer actually ran -- logged ONCE per comp. The settings
        # guard upstream only proves the KNOBS were consistent; it cannot
        # show that the v5 branch was taken at runtime. overnight_v5 asked
        # for v5 and measured no speedup, and nothing in the log could
        # distinguish "v5 ran and did not help" from "v5 silently fell
        # through to v3/v2" -- so say it out loud.
        if not getattr(self, "_kernel_path_logged", False):
            self._kernel_path_logged = True
            if g.get("v4_knots", 0) and int(g.get("v5", 0)):
                _p = f"v5 (mode {1 if int(g['v5']) == 1 else 2})"
            elif g.get("v4_knots", 0):
                _p = "v4"
            elif g.get("v3_n_nodes", 0):
                _p = "v3"
            else:
                _p = "v2"
            logger.info(
                "sig-het scorer: %s  [v3_n_nodes=%s v4_knots=%s v4_band=%s "
                "v5=%s]", _p, g.get("v3_n_nodes", 0), g.get("v4_knots", 0),
                g.get("v4_band", 0), g.get("v5", 0),
            )
        if g.get("v4_knots", 0) and int(g.get("v5", 0)):
            # V5: v4 with the per-candidate fold scratch (r_sparse /
            # dr_sparse) ELIMINATED -- they are an M-fold replication of
            # r_pix modulated by the candidate-independent |c0| row-floor
            # mask that setup_in_model already built, so the scorer rebuilds
            # r/dr in registers and reads ``c0_mask_all`` instead of
            # ``c0_sparse_all``. Identical algebra, identical accumulation
            # order -> bit-identical to v4. ``v5 == 1`` -> phase-aliased
            # shared arena (~5 blocks/SM on an A100 against v4's 1);
            # ``v5 == 2`` -> flat carve at the same arithmetic and traffic
            # (~3 blocks/SM), the A/B that isolates occupancy. Opt-in;
            # default 0 never reaches here.
            _v5_mode = (1 if int(g["v5"]) == 1 else 2) | self._v5_layout_bits()
            if self.c0_mask_all is None:
                raise RuntimeError(
                    "sig-het v5 needs the |c0| row-floor mask, which "
                    "setup_in_model builds alongside the coefficient stash; "
                    "no in-model reference is active.")
            # COMPACT per-reference stash windows: W_slab wide, absolute
            # origins ind_min_f + w_lo[ref]. The full-band stash (v5 over a
            # comp that kept the expansion, or the standalone construction)
            # is the degenerate W_slab == Nf_active + all-zero w_lo, which
            # the kernel indexes identically to the pre-window code.
            _W_slab, _w_lo = self._v5_window_args(num_data)
            self.cpp.gb_signal_het_v5_get_ll(
                self.tdi_wrap, d_h, h_h, self.c0_mask_all,
                self.A0_all, self.A1_all, self.B0_all, self.B1_all,
                self.B0nc_all, self.B1nc_all,
                self.n_sparse_local,
                self._v4_band_arrays[0], self._v4_band_arrays[1],
                self._v4_band_arrays[2],
                x, self.params_ref_all, di, _w_lo,
                N, num_data,
                # node-count CODE (the wrap decodes it): log-polar / Re/Im /
                # Re/Im against the carrier-only reference, per cp_repr.
                _v5_nodes_arg(g, self._resolve_v3_nodes(x, di)), int(g["v4_knots"]),
                9, 1, 2,
                g["Nf"], g["Nt"], g["Nf_active"], _W_slab, g["Nt_active"],
                g["nt_layer"], g["N_sparse_t"], g["stride"],
                g["ind_min_t"], g["ind_min_f"], g["m_half"],
                g["layer_df"], g["dt"], g["Tobs"], g["t0"],
                3, 0, 1,                      # XYZ, project_real=1
                _v5_mode, d_h_im)
            self.last_d_h = d_h.copy()
            self.last_h_h = h_h.copy()
            self.last_d_h_im = _QUAD_SIGN_SIGHET * d_h_im
            return -0.5 * self.d_d + d_h - 0.5 * h_h
        if g.get("v4_knots", 0):
            # V4: fixed-knot ratio evaluation. Same node-eval + log-polar
            # spline FIT as v3, but the fitted ratio is RESAMPLED onto
            # n_knots FIXED (candidate-independent) uniform knot times as
            # linear complex values, and the pixel-time evaluation goes
            # through the fixed-knot not-a-knot cubic spline whose Thomas
            # factorization + per-pixel segment map are precomputed once
            # per call. Consumes the SAME stash as v2/v3. Takes precedence
            # over v3 when both knobs are set (the fit node count still
            # honors v3_n_nodes / the adaptive resolve).
            #
            # FULL-BAND ONLY: v4 indexes the stash with an Nf_active stride
            # and no window origin. setup_in_model only windows for v5, so
            # this can never fire in a consistent comp -- it is the tripwire
            # against a future layout change reaching v4 silently.
            self._assert_full_band_stash("v4")
            self.cpp.gb_signal_het_v4_get_ll(
                self.tdi_wrap, d_h, h_h, self.c0_sparse_all,
                self.A0_all, self.A1_all, self.B0_all, self.B1_all,
                self.B0nc_all, self.B1nc_all,
                self.n_sparse_local,
                self._v4_band_arrays[0], self._v4_band_arrays[1],
                self._v4_band_arrays[2],
                x, self.params_ref_all, di,
                N, num_data,
                self._resolve_v3_nodes(x, di), int(g["v4_knots"]),
                9, 1, 2,
                g["Nf"], g["Nt"], g["Nf_active"], g["Nt_active"],
                g["nt_layer"], g["N_sparse_t"], g["stride"],
                g["ind_min_t"], g["ind_min_f"], g["m_half"],
                g["layer_df"], g["dt"], g["Tobs"], g["t0"],
                3, 0, 1,                      # XYZ, project_real=1
                d_h_im)
            self.last_d_h = d_h.copy()
            self.last_h_h = h_h.copy()
            self.last_d_h_im = _QUAD_SIGN_SIGHET * d_h_im
            return -0.5 * self.d_d + d_h - 0.5 * h_h
        if g.get("v3_n_nodes", 0):
            # V3: ratio-spline candidate build straight into the bin-fold
            # (no FFT / polyphase / division). Consumes the SAME stash as
            # v2 -- setup_in_model needs no v3-specific work.
            self._assert_full_band_stash("v3")     # full-band stride only
            self.cpp.gb_signal_het_v3_get_ll(
                self.tdi_wrap, d_h, h_h, self.c0_sparse_all,
                self.A0_all, self.A1_all, self.B0_all, self.B1_all,
                self.B0nc_all, self.B1nc_all,
                self.n_sparse_local,
                x, self.params_ref_all, di,
                N, num_data,
                self._resolve_v3_nodes(x, di), 9, 1, 2,
                g["Nf"], g["Nt"], g["Nf_active"], g["Nt_active"],
                g["nt_layer"], g["N_sparse_t"], g["stride"],
                g["ind_min_t"], g["ind_min_f"], g["m_half"],
                g["layer_df"], g["dt"], g["Tobs"], g["t0"],
                3, 0, 1,                      # XYZ, project_real=1
                d_h_im)
            self.last_d_h = d_h.copy()
            self.last_h_h = h_h.copy()
            self.last_d_h_im = _QUAD_SIGN_SIGHET * d_h_im
            return -0.5 * self.d_d + d_h - 0.5 * h_h
        self._assert_full_band_stash("v2 (in-kernel)")  # full-band stride only
        self.cpp.gb_signal_het_get_ll_in_kernel(
            self.tdi_wrap, d_h, h_h, self.c0_sparse_all,
            self.A0_all, self.A1_all, self.B0_all, self.B1_all,
            self.B0nc_all, self.B1nc_all,
            self.window_full, self.n_sparse_local,
            x, self.params_ref_all, di,
            N, num_data, 9, 1, 2,
            g["Nf"], g["Nt"], g["Nf_active"], g["Nt_active"],
            g["nt_layer"], g["N_sparse_t"], g["stride"],
            g["ind_min_t"], g["ind_min_f"], g["m_half"],
            g["layer_df"], g["dt"], g["Tobs"], g["t0"],
            3, 0, g["n_sparse_fd"],
            g["tukey_alpha"], g["max_r"], 1,     # project_real=1
            _n_cp_kernel_arg(g), d_h_im)
        self.last_d_h = d_h.copy()
        self.last_h_h = h_h.copy()
        self.last_d_h_im = _QUAD_SIGN_SIGHET * d_h_im
        return -0.5 * self.d_d + d_h - 0.5 * h_h

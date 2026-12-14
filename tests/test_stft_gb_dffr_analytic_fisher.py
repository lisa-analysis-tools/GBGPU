"""Tests of the analytic DFFR Fisher matrix (estimator="analytic" of STFTGBComputations.information_matrix, LAT's
lat_dffr_analytic_fisher.hh), on the grid and the random Hermitian inverse CSDs of test_stft_gb_dffr.py:

* the exact relations of the template: dh/dA = h / A and dh/dphi0 = -i h give F_AA A^2 = F_phi0phi0 and
  F_A,phi0 = 0, and the matrix is exactly symmetric;
* an independent check: the four-point stencil of gb_dffr_fill_template templates at steps scaled to this short grid
  (STEP_FACTORS), summed over the same bins (each segment's own band) with the same inverse CSD;
* a frozen parameter (zero row and column, the rest unchanged), the zero iota row of a face-on source, fast chirps
  up to the limit of the midpoint series and the guard beyond it, and which estimator a call takes;
* CUDA against the CPU and 16 against 32 rows per pass (skipped without a usable GPU), and both windows.

Not covered here: the comparison with a Python reference of the same formula (dual-number port of the build,
midpoint series), which needs the standalone DFFR package.
"""

import unittest

import numpy as np

# ? The module, not its test classes: an imported TestCase would run again in this module.
import tests.test_stft_gb_dffr as dffr_tests
from tests.test_stft_gb_dffr import (
    GB_PARAMS,
    GB_PARAMS_B,
    HAVE_STFT_GB,
    TEST_INDS,
    _cuda_backend_name,
    _DFFRFisherCase,
    _host,
)

#: (shift in steps, weight) of the four-point stencil; the derivative is the weighted sum over 12 steps.
STENCIL = ((1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0))
# ? The stencil's steps over the comp's, per parameter. 16 suffices on one-year grids; on these six days the phase
# ? moves about 60 times less per f0 step and 4000 times less per fdot step, so 16 leaves both in the stencil's rounding
# ? (4e-6). At 1024 and 65536 the gap levels off at 1e-8 or below, the same up to 4 times larger.
STEP_FACTORS = {1: 1024.0, 2: 65536.0}
DEFAULT_STEP_FACTOR = 16.0
#: Side bins the stencil templates carry beyond the comp's, so that every shifted template covers the own band.
EXTRA_SIDE_BINS = 2
# ? The stencil's own rounding and truncation, not the analytic matrix, set this bound (one-year grids, 12 side
# ? bins). Without the M3 term of dM1 this grid gave 4.5e-8.
STENCIL_BOUND = 2e-8
# ? Exact relations: measured at most 5.7e-15 on one-year grids.
IDENTITY_BOUND = 1e-12
# ? CUDA against the CPU: the fused multiply-adds of a CUDA or -march=native build leave 1e-10 against the CPU
# ? values.
GPU_BOUND = 1e-9
# ? 16 against 32 rows per pass on one device: the order of the sums only.
ROWS_BOUND = 1e-12
#: (fdot [Hz/s], bound against the stencil) of chirps past the rounding range of the midpoint series (x = 0.2) and
#: below its limit (x = 1.2): x = 0.37 and x = 1.10 on six-hour segments.
# ? Measured 2.2e-8 at x = 0.37, the floor of this stencil (1e-8 to 4e-8 for any chirp up to x = 0.73), and 2.4e-7
# ? at x = 1.10, the truncation of 8 terms; a wrong moment gives 1e-3 and more.
FAST_CHIRP_BOUNDS = ((1.0e-9, 1e-7), (3.0e-9, 1e-6))
#: A chirp beyond the limit of the midpoint series: x = 1.83 on six-hour segments.
BEYOND_LIMIT_FDOT = 5.0e-9
# ? Time nodes against the direct moments: the interpolation bound of test_stft_gb_dffr_time_nodes.py, which also
# ? covers a panel that falls back to the direct moments (16 against 32 rows per pass).
NODE_BOUND = 1e-9
#: Places of A, phi0 and iota in TEST_INDS.
AMP, PHI0, IOTA = TEST_INDS.index(0), TEST_INDS.index(4), TEST_INDS.index(5)


def _relative(first, second):
    """Largest |first - second| / sqrt(F_ii F_jj) of second, over sources and entries."""
    diagonal = np.abs(np.diagonal(second, axis1=1, axis2=2))
    scale = np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
    return float(np.max(np.abs(first - second) / scale))


def _compact(case, params, side_bins):
    """Compact templates (num_bin, 3, NT, 2 side_bins + 1) and band starts (num_bin, NT) of gb_dffr_fill_template."""
    xp, num_bin, num_times = case.xp, params.shape[0], case.settings.NT
    band = 2 * side_bins + 1
    template = xp.zeros(num_bin * 3 * num_times * band, dtype=np.complex128)
    starts = xp.zeros(num_bin * num_times, dtype=np.int32)
    t_ref, _, generation, linear_envelope, first_order_delays = case.knobs
    case.wrap.gb_dffr_fill_template(
        template, starts, *case._grid(), case._params(params).reshape(-1), num_bin, 9, t_ref, side_bins,
        generation, linear_envelope, first_order_delays,
    )
    return (_host(template).reshape(num_bin, 3, num_times, band), _host(starts).reshape(num_bin, num_times))


def stencil_fisher(case, params, noise_index, steps):
    """The Fisher matrix of the four-point stencil at STEP_FACTORS times the steps, on the own band of each segment
    within the noise rows, contracted with the case's inverse CSD as the kernels contract it."""
    side_bins = case.n_side_bins
    band = 2 * side_bins + 1
    wide = side_bins + EXTRA_SIDE_BINS
    _, own_starts = _compact(case, params, side_bins)
    own_bins = own_starts[:, :, None] + np.arange(band)[None, None, :]
    derivatives = []
    for param in TEST_INDS:
        step = STEP_FACTORS.get(param, DEFAULT_STEP_FACTOR) * steps[param]
        total = 0.0
        for shift, weight in STENCIL:
            shifted = params.copy()
            shifted[:, param] += shift * step
            template, starts = _compact(case, shifted, wide)
            offset = own_bins - starts[:, :, None]
            assert offset.min() >= 0 and offset.max() <= 2 * wide, "a shifted template misses the own band"
            total = total + weight * np.take_along_axis(template, offset[:, None, :, :], axis=3)
        derivatives.append(total / (12.0 * step))
    derivatives = np.stack(derivatives, axis=1)  # (num_bin, derivative, channel, time, band)

    inv_c = _host(case.shim.invC_arr)  # (noise, channel, channel, time, bin)
    num_bins = inv_c.shape[-1]
    inside = (own_bins >= 0) & (own_bins < num_bins)
    times = np.arange(case.settings.NT)[:, None]
    fisher = np.zeros((params.shape[0], len(TEST_INDS), len(TEST_INDS)))
    for source in range(params.shape[0]):
        bins = np.clip(own_bins[source], 0, num_bins - 1)
        pixel_inv_c = inv_c[noise_index[source]][:, :, times, bins]  # (channel, channel, time, band)
        vectors = np.where(inside[source][None, None], derivatives[source], 0.0)
        weighted = np.einsum("cdtb,kdtb->kctb", pixel_inv_c, vectors)
        fisher[source] = np.real(np.einsum("ictb,jctb->ij", np.conj(vectors), weighted))
    return 4.0 * case.settings.df * fisher


def _fast_chirp(fdot):
    """GB_PARAMS with the chirp rate ``fdot``; on six-hour segments x = pi |fdot| (3 h)^2 = 3.66e8 s^2 fdot."""
    fast = GB_PARAMS.copy()
    fast[2] = fdot
    return fast[None, :]


@unittest.skipUnless(HAVE_STFT_GB, "requires the GBGPU STFT-GB build")
class DFFRAnalyticFisherTest(unittest.TestCase):
    """The analytic Fisher matrix on the CPU, per entry relative to sqrt(F_ii F_jj)."""

    backend_name = "cpu"
    #: The symmetric Tukey window of the data in place of the periodic one.
    use_sym_window = False
    SETTINGS = dffr_tests.DFFRFisherTest.SETTINGS

    def _case(self, backend_name=None, **setting):
        return _DFFRFisherCase(backend_name or self.backend_name, use_sym_window=self.use_sym_window, **setting)

    def _sources(self):
        return np.stack([GB_PARAMS, GB_PARAMS_B]), np.array([0, 1], dtype=np.int32)

    def _analytic(self, case, params, noise_index, **options):
        return _host(case.comp.information_matrix(params, noise_index=noise_index, inds=TEST_INDS,
                                                  estimator="analytic", **options))

    def test_exact_relations(self):
        params, noise_index = self._sources()
        for setting in self.SETTINGS:
            with self.subTest(**setting):
                info = self._analytic(self._case(**setting), params, noise_index)
                np.testing.assert_array_equal(info, np.swapaxes(info, 1, 2))
                phase = info[:, PHI0, PHI0]
                amplitude_gap = np.abs(info[:, AMP, AMP] * params[:, 0] ** 2 - phase) / phase
                cross = np.abs(info[:, AMP, PHI0]) / np.sqrt(info[:, AMP, AMP] * phase)
                self.assertLess(float(amplitude_gap.max()), IDENTITY_BOUND)
                self.assertLess(float(cross.max()), IDENTITY_BOUND)

    def test_against_stencil(self):
        params, noise_index = self._sources()
        for setting in self.SETTINGS:
            with self.subTest(**setting):
                case = self._case(**setting)
                steps = case.comp._information_matrix_steps(9, None, None, 1e-6)[0]
                info = self._analytic(case, params, noise_index)
                gap = _relative(info, stencil_fisher(case, params, noise_index, steps))
                self.assertLess(gap, STENCIL_BOUND, msg=f"analytic against stencil {gap:.3e}")

    def test_chunks_of_sources(self):
        # * A budget below one source's tables gives chunks of one source: the same matrices, bit for bit.
        params, noise_index = self._sources()
        case = self._case(**self.SETTINGS[0])
        one_chunk = self._analytic(case, params, noise_index)
        case.comp._DFFR_ANALYTIC_TABLE_BYTES = 1
        np.testing.assert_array_equal(self._analytic(case, params, noise_index), one_chunk)

    def test_frozen_parameter(self):
        params, noise_index = self._sources()
        case = self._case(**self.SETTINGS[0])
        steps = np.asarray(case.comp._information_matrix_steps(9, None, None, 1e-6)[0], dtype=np.float64)
        frozen_steps = steps.copy()
        frozen_steps[6] = 0.0  # * psi
        full = self._analytic(case, params, noise_index, param_eps=steps)
        frozen = self._analytic(case, params, noise_index, param_eps=frozen_steps)
        place = TEST_INDS.index(6)
        self.assertTrue(np.all(frozen[:, place, :] == 0.0) and np.all(frozen[:, :, place] == 0.0))
        keep = [index for index in range(len(TEST_INDS)) if index != place]
        reduced = frozen[:, keep][:, :, keep]
        self.assertLess(_relative(reduced, full[:, keep][:, :, keep]), ROWS_BOUND)

    def test_face_on_iota_row(self):
        face_on = GB_PARAMS.copy()
        face_on[5] = 0.0
        info = self._analytic(self._case(**self.SETTINGS[0]), face_on[None, :], np.zeros(1, dtype=np.int32))
        self.assertTrue(np.all(info[:, IOTA, :] == 0.0) and np.all(info[:, :, IOTA] == 0.0))
        self.assertTrue(np.all(np.isfinite(info)))

    def test_fast_chirps_within_the_limit(self):
        """Up to the limit of the midpoint series the matrix stays analytic, at the truncation of 8 terms."""
        case = self._case(**self.SETTINGS[0])
        steps = case.comp._information_matrix_steps(9, None, None, 1e-6)[0]
        noise_index = np.zeros(1, dtype=np.int32)
        for fdot, bound in FAST_CHIRP_BOUNDS:
            with self.subTest(fdot=fdot):
                params = _fast_chirp(fdot)
                gap = _relative(self._analytic(case, params, noise_index),
                                stencil_fisher(case, params, noise_index, steps))
                self.assertLess(gap, bound, msg=f"analytic against stencil {gap:.3e}")

    def test_guard_raises(self):
        with self.assertRaises(ValueError):
            self._analytic(self._case(**self.SETTINGS[0]), _fast_chirp(BEYOND_LIMIT_FDOT),
                           np.zeros(1, dtype=np.int32))

    def test_estimator_choice(self):
        params, noise_index = self._sources()
        case = self._case(**self.SETTINGS[0])
        default = _host(case.comp.information_matrix(params, noise_index=noise_index, inds=TEST_INDS))
        np.testing.assert_array_equal(default, self._analytic(case, params, noise_index))
        with self.assertRaises(ValueError):
            case.comp.information_matrix(params, noise_index=noise_index, estimator="analytic",
                                         easy_central_difference=True)
        with self.assertRaises(ValueError):
            case.comp.information_matrix(params, noise_index=noise_index, estimator="numerical")


class DFFRAnalyticSymmetricWindowFisherTest(DFFRAnalyticFisherTest):
    use_sym_window = True


@unittest.skipUnless(HAVE_STFT_GB and _cuda_backend_name(), "requires a usable CUDA backend")
class DFFRAnalyticGPUFisherTest(unittest.TestCase):
    """The analytic Fisher matrix on the CUDA backend, against the CPU, with 16 and 32 rows per pass."""

    use_sym_window = False

    def test_gpu_matches_cpu_and_rows(self):
        params, noise_index = np.stack([GB_PARAMS, GB_PARAMS_B]), np.array([0, 1], dtype=np.int32)
        setting = dffr_tests.DFFRFisherTest.SETTINGS[0]
        gpu = _DFFRFisherCase("gpu", use_sym_window=self.use_sym_window, **setting)
        cpu = _DFFRFisherCase("cpu", use_sym_window=self.use_sym_window, **setting)

        def analytic(case):
            return _host(case.comp.information_matrix(params, noise_index=noise_index, inds=TEST_INDS,
                                                      estimator="analytic"))

        gpu.comp._DFFR_ANALYTIC_ROWS_PER_PASS = 32
        kernel = analytic(gpu)
        self.assertLess(_relative(kernel, analytic(cpu)), GPU_BOUND)
        gpu.comp._DFFR_ANALYTIC_ROWS_PER_PASS = 16
        self.assertLess(_relative(analytic(gpu), kernel), ROWS_BOUND)

    def test_fast_chirp_with_time_nodes(self):
        """A chirp near the limit of the midpoint series with time nodes on, as the global fit runs it (panels of 16
        six-hour segments): the matrix of the direct moments, to the bound of the interpolation."""
        case = _DFFRFisherCase("gpu", use_sym_window=self.use_sym_window, **dffr_tests.DFFRFisherTest.SETTINGS[0])
        params, noise_index = _fast_chirp(FAST_CHIRP_BOUNDS[-1][0]), np.zeros(1, dtype=np.int32)

        def analytic(**options):
            return _host(case.comp.information_matrix(params, noise_index=noise_index, inds=TEST_INDS,
                                                      estimator="analytic", **options))

        direct = analytic()
        case.comp.time_node_degree, case.comp.time_node_panel_days = case.comp._check_time_node_settings(4, 4.0)
        self.assertLess(_relative(analytic(), direct), NODE_BOUND)
        np.testing.assert_array_equal(analytic(time_nodes=False), direct)


class DFFRAnalyticSymmetricWindowGPUFisherTest(DFFRAnalyticGPUFisherTest):
    use_sym_window = True


if __name__ == "__main__":
    unittest.main()

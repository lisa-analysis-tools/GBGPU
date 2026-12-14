"""Tests of the DFFR response with time nodes: ``STFTGBComputations(time_node_degree=..., time_node_panel_days=...)``.

The kernels of LAT's ``lat_dffr_chebyshev_nodes.hh`` form the node layout from its numbers and interpolate the
windowed transforms of DFFR in time between the node segments of every panel, keeping the eighteen TDI weights of every
segment. The grids are those of ``test_stft_gb_dffr.py``: six-hour segments of 10 s samples, the band 3.9 to 4.6 mHz,
identity inverse covariance.

* The layout the kernels form: panels of whole passes, Chebyshev node rows, barycentric weights that reproduce
  polynomials up to the degree, leading-coefficient weights, and the errors of a layout the grid cannot take.
* Every segment a node: the time nodes return the direct response, bit for bit on the CPU.
* Interpolation: a degree-4 layout agrees with the direct response, and every panel uses its nodes.
* The consumer identity: fill_global followed by the domain inner product equals get_ll.
* Fallback: a tolerance that no estimate meets, and a source whose band drifts past the capacity of a panel, give the
  direct response; in a batch every source keeps the bits it has alone.
* The F-statistic of T+ and Tx and the analytic Fisher matrix with time nodes.
* The frequency classes and the f0 limit of "auto", the setting and the per-call switch, device replicas, and the
  argument checks.
* CUDA against the CPU (skipped without a usable GPU), and both windows.
"""

import contextlib
import dataclasses
import math
import unittest

import numpy as np
from numpy.polynomial import chebyshev

from lisatools.domaincomputation import KINEMATICS_TABLE_FIELDS
from lisatools.domains import get_stft_settings
from lisatools.response.tdiconfig import TDIConfig

from tests.test_stft_gb_dffr import (
    GB_PARAMS,
    GB_PARAMS_B,
    GB_PARAMS_C,
    HAVE_STFT_GB,
    N_SIDE_BINS,
    SAMPLE_DT,
    SEGMENT_DT,
    _StftCompsShim,
    _cuda_backend_name,
    _host,
    _window_kwargs,
)

if HAVE_STFT_GB:
    from gbgpu.gbcomps import STFTGBComputations

DAY = 86400.0
#: Six-hour segments per day: a layout's panel length counts days, the panels count segments.
SEGMENTS_PER_DAY = DAY / SEGMENT_DT


@dataclasses.dataclass(frozen=True)
class Layout:
    """A time-node layout of a test: the comp's two settings and its two constants, which a test may change."""

    degree: object
    panel_days: float
    tolerance: float = 1.0e-6
    guard_bins: int = 1


#: Degree 4 on panels of 16 segments (four days): the 24-segment grid has panels of 16 and 8 segments.
LAYOUT = Layout(4, 16 / SEGMENTS_PER_DAY)
#: Panels of 16 segments with every segment a node and no guard: unit weights everywhere. The tolerance lets every
#: panel use its nodes; the estimate of degree 15 sits at rounding times large weights.
EVERY_SEGMENT = Layout(15, 16 / SEGMENTS_PER_DAY, tolerance=1.0, guard_bins=0)
# ? First set to 1e-9 from the carrier's motion alone; measured 1.1e-9 to 2.6e-9 at degree 4. The error
# ? falls from 4e-6 (degree 1) to 1.3e-9 (degree 3) and then only slowly (4e-10 at degree 8): a floor from the bends
# ? of the interpolated orbit table in the chirp rate, which the direct response follows segment by segment. A wrong
# ? weight or index gives errors of 1e-3 and more.
INTERPOLATION_BOUND = 1e-7
# ? CUDA against the CPU, and the time nodes against the direct response on the GPU, where the tiles differ in their
# ? rows per pass and so in the order of the sums: the bound of test_stft_gb_dffr.py.
GPU_RELATIVE_BOUND = 1e-12
#: The 8 parameters of the global fit, for the analytic Fisher matrix.
FISHER_INDS = [0, 1, 2, 4, 5, 6, 7, 8]
# ? Per entry over sqrt(F_ii F_jj), the Fisher matrix with LAYOUT against the direct one: measured 3.4e-12 to 1.2e-11
# ? on both windows; a wrong weight or index gives 1e-3 and more.
FISHER_INTERPOLATION_BOUND = 1e-9
# ? Per entry over sqrt(F_ii F_jj), the Fisher matrix with every segment a node against the direct one on the CPU: the
# ? node sums of M3 are single precision, so M3 at a node differs by its rounding. Measured 3.4e-15 and 4.0e-15 on the
# ? two windows.
FISHER_SINGLE_M3_BOUND = 1e-13
# ? CUDA against the CPU for the analytic Fisher matrix, per entry: the bound of test_stft_gb_dffr_analytic_fisher.py
# ? (fused multiply-adds of the GPU build against the CPU's).
FISHER_GPU_BOUND = 1e-9
# * 1.2e-9 Hz/s moves the carrier by 8 bins between the end nodes of the first panel (3.75 days) and by 4 in the
# * last (1.75 days): node bands of 17 and 13 bins, wider than the capacity of 2 * 3 + 1 + 2 + 2 = 11.
FAST_FDOT = 1.2e-9
#: (segments, longest panel in days, degree) of one-day segments: production grids and two short grids with a merged
#: last panel.
LAYOUT_CASES = ((365, 96.0, 8), (365, 192.0, 8), (713, 96.0, 10), (33, 16.0, 8), (97, 32.0, 4))


def _layout_comp(degree, panel_days, backend_name="cpu"):
    """A comp that only holds time-node settings, for the layout diagnostic."""
    return STFTGBComputations(None, 1.0, force_backend=backend_name, time_node_degree=degree,
                              time_node_panel_days=panel_days)


class _TimeNodeCase:
    """One grid on one backend: a DFFR comp bound to the stand-in, with the comp's methods per call."""

    def __init__(self, backend_name, num_segments=24, window_alpha=0.5, use_sym_window=True,
                 tdi="2nd generation", layout=None):
        num_samples = int(round(num_segments * SEGMENT_DT / SAMPLE_DT))
        self.settings = get_stft_settings(
            np.arange(num_samples) * SAMPLE_DT, SEGMENT_DT, min_freq=3.9e-3, max_freq=4.6e-3,
            force_backend=backend_name)
        self.comp = STFTGBComputations(
            stft_comps=None, T=num_samples * SAMPLE_DT, t_ref=0.0, orbits=None,
            tdi_config=TDIConfig(tdi, force_backend=backend_name), force_backend=backend_name,
            n_side_bins=N_SIDE_BINS, linear_envelope=True, response="dffr", first_order_delays=True,
            time_node_degree=None if layout is None else layout.degree,
            time_node_panel_days=96.0 if layout is None else layout.panel_days)
        if layout is not None:
            self.comp._TIME_NODE_TOLERANCE, self.comp._TIME_NODE_GUARD_BINS = layout.tolerance, layout.guard_bins
        self.xp = self.comp.xp
        self.shim = self._shim(window_alpha, use_sym_window)
        self.comp.stft_comps = self.shim

    def _shim(self, window_alpha, use_sym_window):
        settings, backend, xp = self.settings, self.comp.backend, self.xp
        nt, nf, nch = settings.NT, settings.NF_active, 3
        self.table_arrays = {name: xp.zeros(int(np.prod(shape)) * nt) for name, shape in KINEMATICS_TABLE_FIELDS}
        table = backend.KinematicsTableWrap(settings.t0 + 0.5 * settings.dt, settings.dt, nt,
                                            *self.table_arrays.values())
        table.build(self.comp.cpp_orbits)
        rng = np.random.default_rng(1234)
        data = rng.standard_normal((1, nch, nt, nf)) + 1j * rng.standard_normal((1, nch, nt, nf))
        inverse_covariance = np.zeros((1, nch, nch, nt, nf), dtype=np.complex128)
        for channel in range(nch):
            inverse_covariance[:, channel, channel] = 1.0
        data = xp.asarray(np.ascontiguousarray(data.astype(np.complex128)))
        inverse_covariance = xp.asarray(inverse_covariance)
        domain = backend.STFTDomainWrap(
            nt, nf, nch, settings.t0, settings.min_freq, settings.max_freq, settings.dt, settings.df,
            data.reshape(-1), inverse_covariance.reshape(-1), 1, 1, backend.TDITypeDict["XYZ"])
        fresnel = backend.STFTFresnelWrap(
            nt, nf, nch, settings.t0, settings.min_freq, settings.max_freq, settings.dt, settings.df,
            window_alpha=window_alpha, use_midpoint=False, **_window_kwargs(use_sym_window, window_alpha))
        shim = _StftCompsShim(fresnel, domain, table, True, "XYZ")
        shim.keepalive = (data, inverse_covariance)
        return shim

    @contextlib.contextmanager
    def layout(self, layout):
        """The comp with ``layout`` for the calls inside, which then pass time_nodes=None; None keeps the comp's
        setting and False runs the direct response."""
        if layout is None or layout is False:
            yield layout
            return
        comp = self.comp
        saved = (comp.time_node_degree, comp.time_node_panel_days, comp._TIME_NODE_TOLERANCE,
                 comp._TIME_NODE_GUARD_BINS)
        comp.time_node_degree, comp.time_node_panel_days = layout.degree, layout.panel_days
        comp._TIME_NODE_TOLERANCE, comp._TIME_NODE_GUARD_BINS = layout.tolerance, layout.guard_bins
        try:
            yield None
        finally:
            (comp.time_node_degree, comp.time_node_panel_days, comp._TIME_NODE_TOLERANCE,
             comp._TIME_NODE_GUARD_BINS) = saved

    def get_ll(self, params, layout=None):
        with self.layout(layout) as time_nodes:
            self.comp.get_ll_stft(params, time_nodes=time_nodes)
        return _host(self.comp.d_h_out), _host(self.comp.h_h_out)

    def fill_global(self, params, layout=None):
        templates = self.xp.zeros((1, 3, self.settings.NT, self.settings.NF_active), dtype=np.complex128)
        with self.layout(layout) as time_nodes:
            self.comp.fill_global_stft(params, templates, time_nodes=time_nodes)
        return _host(templates)

    def fstat(self, params, layout=None):
        """(N, upper triangle of M, 2F) of the two-template F-statistic on the host."""
        with self.layout(layout) as time_nodes:
            return tuple(_host(array) for array in self.comp.get_fstat_terms_stft(params, time_nodes=time_nodes))

    def fisher(self, params, layout=None):
        with self.layout(layout) as time_nodes:
            return _host(self.comp.information_matrix(params, inds=FISHER_INDS, estimator="analytic",
                                                      time_nodes=time_nodes))

    def panels(self, params, layout=None):
        with self.layout(layout):
            return {name: _host(array) for name, array in self.comp.time_node_panels(params).items()}

    def node_sums_per_source(self, layout):
        with self.layout(layout):
            return self.comp._time_node_sizes(self.shim, (layout.degree, layout.panel_days))[1]

    def domain_inner_product(self, templates):
        """(d|h) and (h|h) of a template grid through the domain's own inner product."""
        d_h = self.xp.zeros(1, dtype=np.complex128)
        h_h = self.xp.zeros(1, dtype=np.complex128)
        self.shim.cpp_domain.compute_likelihood_terms(
            d_h, h_h, self.xp.asarray(templates).reshape(-1), self.xp.asarray([0.0]),
            self.xp.asarray([self.settings.min_freq]), 1, self.xp.zeros(1, dtype=np.int32),
            self.xp.zeros(1, dtype=np.int32), self.settings.NT, self.settings.NF_active, False)
        return _host(d_h), _host(h_h)


@unittest.skipUnless(HAVE_STFT_GB, "requires the GBGPU STFT-GB build")
class LayoutTest(unittest.TestCase):
    """The layout the kernels form (``time_node_layout``, the same functions as the kernels, on the host)."""

    def layout(self, num_segments, panel_days, degree):
        return _layout_comp(degree, panel_days).time_node_layout(num_segments, DAY)

    def test_examples(self):
        arrays = self.layout(365, 96.0, 8)
        np.testing.assert_array_equal(arrays["panel_first_row"], [0, 96, 192, 288, 365])
        np.testing.assert_array_equal(arrays["node_rows"][0], [0, 4, 14, 29, 48, 66, 81, 91, 95])
        np.testing.assert_array_equal(self.layout(33, 16.0, 8)["panel_first_row"], [0, 16, 33])
        # * As many nodes as segments: every segment of a panel is a node.
        np.testing.assert_array_equal(self.layout(32, 16.0, 15)["node_rows"], np.arange(32).reshape(2, 16))

    def test_panels_and_node_rows(self):
        for num_segments, days, degree in LAYOUT_CASES:
            with self.subTest(num_segments=num_segments, days=days, degree=degree):
                arrays = self.layout(num_segments, days, degree)
                bounds, rows = arrays["panel_first_row"], arrays["node_rows"]
                lengths = np.diff(bounds)
                self.assertEqual(bounds[0], 0)
                self.assertEqual(bounds[-1], num_segments)
                self.assertTrue(np.all(bounds[1:-1] % 16 == 0))
                self.assertTrue(np.all(lengths >= degree + 1))
                # * Only a last panel that took in a short remainder may exceed the longest length.
                longest = (int(days) // 16) * 16
                self.assertTrue(np.all(lengths[:-1] <= longest))
                self.assertLess(lengths[-1], longest + degree + 1)
                for panel in range(rows.shape[0]):
                    first, last = rows[panel, 0], rows[panel, -1]
                    self.assertEqual(first, bounds[panel])
                    self.assertEqual(last, bounds[panel + 1] - 1)
                    self.assertTrue(np.all(np.diff(rows[panel]) >= 1))
                    exact = 0.5 * (first + last) + 0.5 * (last - first) * np.cos(np.pi * np.arange(degree + 1) / degree)
                    self.assertLessEqual(np.abs(np.sort(exact) - rows[panel]).max(), 0.5)

    def test_weights(self):
        """Rows that sum to one, unit rows at the nodes, Chebyshev polynomials up to the degree reproduced to
        rounding, and leading weights that pick the coefficient of T_N alone."""
        for num_segments, days, degree in LAYOUT_CASES:
            arrays = self.layout(num_segments, days, degree)
            weights, rows, leading = arrays["weights"], arrays["node_rows"], arrays["leading_weights"]
            np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=1e-13)
            for panel in range(rows.shape[0]):
                first, last = arrays["panel_first_row"][panel], arrays["panel_first_row"][panel + 1]
                with self.subTest(num_segments=num_segments, panel=panel):
                    for node, row in enumerate(rows[panel]):
                        np.testing.assert_array_equal(weights[row], np.eye(degree + 1)[node])
                    centre, half = 0.5 * (rows[panel, -1] + rows[panel, 0]), 0.5 * (rows[panel, -1] - rows[panel, 0])
                    node_positions = (rows[panel] - centre) / half
                    target_positions = (np.arange(first, last) - centre) / half
                    for order in range(degree + 1):
                        unit = np.eye(degree + 1)[order]
                        interpolated = weights[first:last] @ chebyshev.chebval(node_positions, unit)
                        np.testing.assert_allclose(
                            interpolated, chebyshev.chebval(target_positions, unit), rtol=0.0, atol=1e-13)
                        coefficient = leading[panel] @ chebyshev.chebval(node_positions, unit)
                        self.assertAlmostEqual(coefficient, 1.0 if order == degree else 0.0, delta=1e-12)

    def test_errors(self):
        """Layouts the grid cannot take raise when the kernels form them, settings out of range at the comp."""
        with self.assertRaises(ValueError):
            _layout_comp(0, 96.0)
        with self.assertRaises(ValueError):
            _layout_comp(8, -1.0)
        with self.assertRaises(ValueError):
            _layout_comp("degree", 96.0)
        with self.assertRaises(ValueError):
            self.layout(365, 96.0, 16)
        with self.assertRaises(ValueError):
            self.layout(365, 10.0, 8)
        with self.assertRaises(ValueError):
            self.layout(5, 96.0, 8)
        # * Fifteen nodes on a panel of sixteen segments: two would share a segment.
        with self.assertRaises(ValueError):
            self.layout(64, 16.0, 14)
        with self.assertRaises(ValueError):
            _layout_comp("auto", 96.0).time_node_layout(365, DAY)


@unittest.skipUnless(HAVE_STFT_GB, "requires the GBGPU STFT-GB build")
class TimeNodeTest(unittest.TestCase):
    """The time-node tile on the CPU, symmetric window."""

    backend_name = "cpu"
    use_sym_window = True
    #: Largest difference from the direct response where the two must agree exactly: bits on the CPU.
    exact_bound = 0.0

    def _case(self, **options):
        return _TimeNodeCase(self.backend_name, use_sym_window=self.use_sym_window, **options)

    def assert_close(self, actual, expected, bound, name):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if bound == 0.0:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            return
        scale = np.abs(expected).max()
        self.assertGreater(scale, 0.0, name)
        self.assertLessEqual(np.abs(actual - expected).max(), bound * scale, name)

    def test_every_segment_a_node(self):
        """With unit weights and the anchor bin of the row, every pixel is the direct pixel."""
        case = self._case(num_segments=32)
        for params in (GB_PARAMS, GB_PARAMS_B):
            with self.subTest(params=params[1]):
                panels = case.panels(params, EVERY_SEGMENT)
                np.testing.assert_array_equal(panels["uses_nodes"], 1)
                # * One band start per panel: the node band is one band wide, so the anchors are those of the rows.
                np.testing.assert_array_equal(panels["node_width"], 2 * N_SIDE_BINS + 1)
                for name, nodes, direct in zip(
                        ("d_h", "h_h"), case.get_ll(params, EVERY_SEGMENT), case.get_ll(params, False)):
                    self.assert_close(nodes, direct, self.exact_bound, name)
                self.assert_close(case.fill_global(params, EVERY_SEGMENT), case.fill_global(params, False),
                                  self.exact_bound, "fill_global")

    def test_interpolation_agrees_with_direct(self):
        case = self._case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        panels = case.panels(batch, LAYOUT)
        np.testing.assert_array_equal(panels["uses_nodes"], 1)
        self.assertTrue(np.all(panels["estimate"] <= LAYOUT.tolerance))
        for index, params in enumerate(batch):
            with self.subTest(source=index):
                nodes, direct = case.fill_global(params, LAYOUT), case.fill_global(params, False)
                self.assert_close(nodes, direct, INTERPOLATION_BOUND, "fill_global")
                d_h, h_h = case.get_ll(params, LAYOUT)
                d_h_direct, h_h_direct = case.get_ll(params, False)
                self.assertLessEqual(abs(h_h[0] - h_h_direct[0]), INTERPOLATION_BOUND * abs(h_h_direct[0]))
                self.assertLessEqual(abs(d_h[0] - d_h_direct[0]), INTERPOLATION_BOUND * np.sqrt(abs(h_h_direct[0])))

    def test_fill_global_matches_get_ll(self):
        case = self._case()
        d_h, h_h = case.get_ll(GB_PARAMS, LAYOUT)
        d_h_fill, h_h_fill = case.domain_inner_product(case.fill_global(GB_PARAMS, LAYOUT))
        self.assertGreater(h_h[0].real, 0.0)
        np.testing.assert_allclose(d_h_fill, d_h, rtol=1e-10, atol=0)
        np.testing.assert_allclose(h_h_fill, h_h, rtol=1e-10, atol=0)

    def test_tolerance_fallback_is_the_direct_response(self):
        """A tolerance that no estimate meets sends every panel to the direct pixel."""
        case = self._case()
        strict = dataclasses.replace(LAYOUT, tolerance=1e-300)
        panels = case.panels(GB_PARAMS, strict)
        np.testing.assert_array_equal(panels["uses_nodes"], 0)
        self.assertTrue(np.all(panels["estimate"] > 0.0))
        for name, nodes, direct in zip(("d_h", "h_h"), case.get_ll(GB_PARAMS, strict), case.get_ll(GB_PARAMS, False)):
            self.assert_close(nodes, direct, self.exact_bound, name)
        self.assert_close(case.fill_global(GB_PARAMS, strict), case.fill_global(GB_PARAMS, False), self.exact_bound,
                          "fill_global")

    def test_wide_band_fallback_and_batches(self):
        """A source that drifts past the band capacity takes the direct response; a batch keeps each source's bits."""
        case = self._case()
        fast = GB_PARAMS.copy()
        fast[2] = FAST_FDOT
        panels = case.panels(fast, LAYOUT)
        np.testing.assert_array_equal(panels["uses_nodes"], 0)
        np.testing.assert_array_equal(panels["estimate"], -1.0)
        for name, nodes, direct in zip(("d_h", "h_h"), case.get_ll(fast, LAYOUT), case.get_ll(fast, False)):
            self.assert_close(nodes, direct, self.exact_bound, name)
        batch = np.stack([GB_PARAMS, fast, GB_PARAMS_B])
        d_h_batch, h_h_batch = case.get_ll(batch, LAYOUT)
        for index, params in enumerate(batch):
            d_h, h_h = case.get_ll(params, LAYOUT)
            np.testing.assert_array_equal(d_h_batch[index], d_h[0])
            np.testing.assert_array_equal(h_h_batch[index], h_h[0])

    def _classes_case(self):
        """A case with "auto" on a table of two classes split at 4.25 mHz, between GB_PARAMS (4.230 mHz) and
        GB_PARAMS_B (4.280 mHz), with LAYOUT below and degree 3 above; and the layout of each source of the batch."""
        case = self._case()
        other = dataclasses.replace(LAYOUT, degree=3)
        table = ((4.25e-3, LAYOUT.degree, LAYOUT.panel_days), (math.inf, other.degree, other.panel_days))
        case.comp._TIME_NODE_AUTO = {"a100": table, "h100": table}
        return case, Layout("auto", LAYOUT.panel_days), (LAYOUT, other, other)

    def test_frequency_classes(self):
        """A batch over two classes of "auto" gives every source the bits of its own class's layout; the diagnostics
        take one layout."""
        case, auto, layouts = self._classes_case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        d_h, h_h = case.get_ll(batch, auto)
        expected = case.xp.zeros((1, 3, case.settings.NT, case.settings.NF_active), dtype=np.complex128)
        for index, (params, layout) in enumerate(zip(batch, layouts)):
            d_h_one, h_h_one = case.get_ll(params, layout)
            np.testing.assert_array_equal(d_h[index], d_h_one[0])
            np.testing.assert_array_equal(h_h[index], h_h_one[0])
            expected = expected + case.xp.asarray(case.fill_global(params, layout))
        self.assert_close(case.fill_global(batch, auto), _host(expected), 1e-13, "fill_global")
        with self.assertRaises(ValueError):
            case.panels(batch, auto)

    def test_occupancy(self):
        """Blocks per SM of the layout on the device, -1 on the CPU; a layout whose block does not fit is refused."""
        case = self._case(layout=LAYOUT)
        occupancy = case.comp.time_node_occupancy()
        self.assertGreater(occupancy["arena_bytes"], 0)
        if self.backend_name == "cpu":
            self.assertEqual(occupancy["blocks_per_sm"], -1)
            return
        self.assertGreaterEqual(occupancy["blocks_per_sm"], 1)
        # * 400 side bins give node sums of about 386 kB for the five nodes of LAYOUT, beyond any block.
        case.comp.n_side_bins = 400
        self.assertEqual(case.comp.time_node_occupancy()["blocks_per_sm"], 0)
        with self.assertRaises(ValueError):
            case.comp.get_ll_stft(GB_PARAMS)

    def test_block_just_below_the_default_shared_memory(self):
        """A block that takes just under the 48 kB of shared memory a launch gets by default: with the static shared
        memory of its kernels it lies above them, so the launch must raise the limit. The node kernel failed here."""
        if self.backend_name == "cpu":
            self.skipTest("the shared memory of a block is limited on the GPU only")
        # * Degree 10 at 12 side bins: 48 896 bytes of dynamic shared memory per block.
        case = self._case(layout=Layout(10, 16 / SEGMENTS_PER_DAY))
        case.comp.n_side_bins = 12
        arena_bytes = case.comp.time_node_occupancy()["arena_bytes"]
        self.assertTrue(47 * 1024 < arena_bytes <= 48 * 1024, msg=f"the block takes {arena_bytes} bytes")
        for name, nodes, direct in zip(("d_h", "h_h"), case.get_ll(GB_PARAMS), case.get_ll(GB_PARAMS, False)):
            self.assert_close(nodes, direct, INTERPOLATION_BOUND, name)
        case.fstat(GB_PARAMS)

    def test_chunks_keep_every_source(self):
        """A small scratch runs a batch of three in chunks: get_ll keeps the bits of one chunk, and fill_global, whose
        sources add into one grid, agrees to the bound of the backend."""
        case = self._case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        d_h_one, h_h_one = case.get_ll(batch, LAYOUT)
        templates_one = case.fill_global(batch, LAYOUT)
        case.comp._TIME_NODE_SCRATCH_BYTES = 2 * 16 * case.node_sums_per_source(LAYOUT)
        d_h_two, h_h_two = case.get_ll(batch, LAYOUT)
        np.testing.assert_array_equal(d_h_two, d_h_one)
        np.testing.assert_array_equal(h_h_two, h_h_one)
        self.assert_close(case.fill_global(batch, LAYOUT), templates_one, self.exact_bound, "fill_global")

    def test_rows_outside_the_node_band_take_the_direct_response(self):
        """A panel on the nodes whose carrier peaks between its nodes: the pixels that leave the node band take the
        direct pixel from the completed table of their pass."""
        case = self._case()
        # * 1e-9 Hz/s with fddot = -fdot / t_peak: the carrier peaks near row 8, about 1.4 bins above the band of the
        # * two nodes of degree 1 on rows 0 and 15, while those span less than the capacity without a guard.
        peaking = GB_PARAMS.copy()
        peaking[2] = 1.0e-9
        peaking[3] = -peaking[2] / (8.5 * SEGMENT_DT)
        layout = Layout(1, 16 / SEGMENTS_PER_DAY, tolerance=1e300, guard_bins=0)
        panels = case.panels(peaking, layout)
        self.assertEqual(panels["uses_nodes"][0, 0], 1)
        nodes, direct = case.fill_global(peaking, layout), case.fill_global(peaking, False)
        support = np.abs(direct[0]).sum(axis=0) > 0.0
        columns = np.arange(case.settings.NF_active)
        node_start, node_width = panels["node_start"][0, 0], panels["node_width"][0, 0]
        outside = support & ((columns < node_start) | (columns >= node_start + node_width))[None, :]
        outside[16:] = False
        self.assertTrue(outside.any(), "no pixel of the first panel leaves its node band")
        self.assert_close(nodes[0][:, outside], direct[0][:, outside], self.exact_bound, "outside the node band")

    # * The F-statistic of the two templates T+ and Tx, which share one set of node sums per panel.

    def assert_fstat_close(self, actual, expected, bound, name):
        for label, values, reference in zip(("N", "M", "2F"), actual, expected):
            self.assert_close(values, reference, bound, f"{name} {label}")

    def test_fstat_every_segment_a_node(self):
        case = self._case(num_segments=32)
        batch = np.stack([GB_PARAMS, GB_PARAMS_B])
        np.testing.assert_array_equal(case.panels(batch, EVERY_SEGMENT)["uses_nodes"], 1)
        self.assert_fstat_close(case.fstat(batch, EVERY_SEGMENT), case.fstat(batch, False), self.exact_bound,
                                "every segment a node")

    def test_fstat_interpolation_agrees_with_direct(self):
        """N within the bound times sqrt(M), M within the bound times M, and 2F accordingly; panels of 32 segments,
        which allow passes of 32 rows on the GPU, as well as those of 16."""
        for num_segments, layout in ((24, LAYOUT), (64, Layout(LAYOUT.degree, 32 / SEGMENTS_PER_DAY))):
            with self.subTest(panel_days=layout.panel_days):
                case = self._case(num_segments=num_segments)
                batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
                np.testing.assert_array_equal(case.panels(batch, layout)["uses_nodes"], 1)
                projections, overlaps, two_f = case.fstat(batch, layout)
                projections_direct, overlaps_direct, two_f_direct = case.fstat(batch, False)
                norms = np.abs(overlaps_direct).max(axis=1)
                self.assertTrue(np.all(norms > 0.0))
                self.assertTrue(np.all(np.abs(overlaps - overlaps_direct).max(axis=1) <= INTERPOLATION_BOUND * norms))
                self.assertTrue(np.all(np.abs(projections - projections_direct).max(axis=1)
                                       <= INTERPOLATION_BOUND * np.sqrt(norms)))
                # ? 2F is quadratic in N over M, so its change is about twice the bound times sqrt(2F); 10x leaves
                # ? room.
                self.assertTrue(np.all(np.abs(two_f - two_f_direct)
                                       <= 10 * INTERPOLATION_BOUND * (1.0 + np.abs(two_f_direct))))

    def test_fstat_plus_template_is_get_ll(self):
        """(d|T+) and (T+|T+) are get_ll's (d|h) and (h|h) at A = 2, phi0 = 0, iota = pi/2 and psi = 0 with the same
        layout: the node kernel takes the slots of T+."""
        case = self._case()
        plus = GB_PARAMS.copy()
        plus[[0, 4, 5, 6]] = (2.0, 0.0, np.pi / 2.0, 0.0)
        projections, overlaps, _ = case.fstat(GB_PARAMS, LAYOUT)
        d_h, h_h = case.get_ll(plus, LAYOUT)
        np.testing.assert_allclose(projections[0, 0], d_h[0].real, rtol=1e-12, atol=0)
        np.testing.assert_allclose(projections[0, 2], -d_h[0].imag, rtol=1e-12, atol=0)
        np.testing.assert_allclose(overlaps[0, 0], h_h[0].real, rtol=1e-12, atol=0)

    def test_fstat_fallback_classes_and_chunks(self):
        """A tolerance that no estimate meets gives the direct F-statistic; a batch over two classes gives each source
        the bits of its class's layout; a small scratch keeps the bits of one chunk."""
        case, auto, layouts = self._classes_case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        strict = dataclasses.replace(LAYOUT, tolerance=1e-300)
        self.assert_fstat_close(case.fstat(batch, strict), case.fstat(batch, False), self.exact_bound, "fallback")

        by_class = case.fstat(batch, auto)
        for index, layout in enumerate(layouts):
            for values, alone in zip(by_class, case.fstat(batch[index], layout)):
                np.testing.assert_array_equal(values[index], alone[0])

        one_chunk = case.fstat(batch, LAYOUT)
        case.comp._TIME_NODE_SCRATCH_BYTES = 2 * 16 * case.node_sums_per_source(LAYOUT)
        for values, reference in zip(case.fstat(batch, LAYOUT), one_chunk):
            np.testing.assert_array_equal(values, reference)

    # * The analytic Fisher matrix, whose moments M0 to M3 come from the node sums of the panel.

    def assert_fisher_close(self, actual, expected, bound, name):
        """Largest difference per entry over sqrt(F_ii F_jj) of the expected matrices; bits for a bound of zero."""
        if bound == 0.0:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
            return
        diagonal = np.einsum("...ii->...i", expected)
        scale = np.sqrt(np.abs(diagonal[..., :, None] * diagonal[..., None, :]))
        self.assertLessEqual(float(np.max(np.abs(actual - expected) / scale)), bound, name)

    def test_fisher_every_segment_a_node(self):
        """Unit weights and a node band one band wide: every pixel takes its own moments, M3 to single precision."""
        case = self._case(num_segments=32)
        batch = np.stack([GB_PARAMS, GB_PARAMS_B])
        np.testing.assert_array_equal(case.panels(batch, EVERY_SEGMENT)["uses_nodes"], 1)
        # * The larger of the backend's bound and that of M3's rounding: 1e-13 on the CPU, 1e-12 on the GPU.
        bound = max(self.exact_bound, FISHER_SINGLE_M3_BOUND)
        self.assert_fisher_close(case.fisher(batch, EVERY_SEGMENT), case.fisher(batch, False), bound,
                                 "every segment a node")

    def test_fisher_interpolation_agrees_with_direct(self):
        case = self._case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        np.testing.assert_array_equal(case.panels(batch, LAYOUT)["uses_nodes"], 1)
        self.assert_fisher_close(case.fisher(batch, LAYOUT), case.fisher(batch, False),
                                 FISHER_INTERPOLATION_BOUND, "interpolation")

    def test_fisher_fallback_and_classes(self):
        """A tolerance that no estimate meets gives the direct matrices; a batch over two classes gives each source the
        matrix of its class's layout."""
        case, auto, layouts = self._classes_case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        strict = dataclasses.replace(LAYOUT, tolerance=1e-300)
        self.assert_fisher_close(case.fisher(batch, strict), case.fisher(batch, False), self.exact_bound, "fallback")
        by_class = case.fisher(batch, auto)
        for index, layout in enumerate(layouts):
            np.testing.assert_array_equal(by_class[index], case.fisher(batch[index], layout)[0])

    # * The f0 limit of "auto": the direct response from the limit on.

    def _limit_case(self):
        """A case with "auto" on one class of LAYOUT and the f0 limit at 4.25 mHz, between GB_PARAMS (4.230 mHz) and
        the two other sources; and what each source of the batch takes: LAYOUT below the limit, the direct response
        (False) from the limit on."""
        case = self._case()
        table = ((math.inf, LAYOUT.degree, LAYOUT.panel_days),)
        case.comp._TIME_NODE_AUTO = {"a100": table, "h100": table}
        case.comp.set_time_node_f0_limit(4.25e-3)
        return case, Layout("auto", LAYOUT.panel_days), (LAYOUT, False, False)

    def test_f0_limit_gives_the_direct_response(self):
        """In a batch across the f0 limit of "auto" every source keeps the bits of its own side: its layout below the
        limit, the direct response from the limit on."""
        case, auto, taken = self._limit_case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        d_h, h_h = case.get_ll(batch, auto)
        fstat, fisher = case.fstat(batch, auto), case.fisher(batch, auto)
        expected = case.xp.zeros((1, 3, case.settings.NT, case.settings.NF_active), dtype=np.complex128)
        for index, (params, layout) in enumerate(zip(batch, taken)):
            d_h_one, h_h_one = case.get_ll(params, layout)
            np.testing.assert_array_equal(d_h[index], d_h_one[0])
            np.testing.assert_array_equal(h_h[index], h_h_one[0])
            for values, alone in zip(fstat, case.fstat(params, layout)):
                np.testing.assert_array_equal(values[index], alone[0])
            np.testing.assert_array_equal(fisher[index], case.fisher(params, layout)[0])
            expected = expected + case.xp.asarray(case.fill_global(params, layout))
        self.assert_close(case.fill_global(batch, auto), _host(expected), 1e-13, "fill_global")

    def test_one_side_of_the_f0_limit_is_one_class(self):
        """A batch on one side of the f0 limit runs as it is: no class and the bits of the direct response from the
        limit on, the whole batch on its layout below."""
        case, auto, _ = self._limit_case()
        above, below = np.stack([GB_PARAMS_B, GB_PARAMS_C]), np.stack([GB_PARAMS, GB_PARAMS])
        with case.layout(auto):
            self.assertEqual(case.comp._time_node_classes(case.comp._prep_params(above), None), [])
            self.assertEqual(case.comp._time_node_classes(case.comp._prep_params(below), None),
                             [((LAYOUT.degree, LAYOUT.panel_days), None)])
        for name, limited, direct in zip(("d_h", "h_h"), case.get_ll(above, auto), case.get_ll(above, False)):
            np.testing.assert_array_equal(limited, direct, err_msg=name)
        np.testing.assert_array_equal(case.fill_global(above, auto), case.fill_global(above, False))
        np.testing.assert_array_equal(case.fisher(above, auto), case.fisher(above, False))
        for name, limited, layout in zip(("d_h", "h_h"), case.get_ll(below, auto), case.get_ll(below, LAYOUT)):
            np.testing.assert_array_equal(limited, layout, err_msg=name)

    def test_f0_limit_setting(self):
        """The limit is the standard unless the constructor or the setter gives one; a replica built after the setter
        holds its value, and an infinite limit keeps every class of the table."""
        comp = _layout_comp("auto", 96.0, self.backend_name)
        self.assertEqual(comp.time_node_f0_limit, comp._TIME_NODE_AUTO_F0_LIMIT)
        self.assertIsNone(comp._time_node_auto_classes()[-1][1])
        comp.set_time_node_f0_limit(9.86e-3)
        self.assertEqual(comp._time_node_auto_classes()[0][0], 9.86e-3)
        self.assertEqual(len(comp._time_node_auto_classes()), 2)
        twin = STFTGBComputations(*comp._ctor_args, **comp._ctor_kwargs)
        self.assertEqual(twin.time_node_f0_limit, 9.86e-3)
        lifted = STFTGBComputations(None, 1.0, force_backend=self.backend_name, time_node_degree="auto",
                                    time_node_f0_limit=math.inf)
        self.assertEqual(len(lifted._time_node_auto_classes()), 3)
        self.assertTrue(all(layout is not None for _, layout in lifted._time_node_auto_classes()))
        for wrong in (0.0, -1.0, "10", True, float("nan")):
            with self.assertRaises(ValueError):
                comp.set_time_node_f0_limit(wrong)

    def test_setting_and_switch(self):
        """The comp's setting is the default of every call; time_nodes=False runs the direct response, and without
        time nodes on the comp every call is direct."""
        with_layout, without = self._case(layout=LAYOUT), self._case()
        batch = np.stack([GB_PARAMS, GB_PARAMS_B])
        for name, built, set_per_call in zip(("d_h", "h_h"), with_layout.get_ll(batch),
                                             without.get_ll(batch, LAYOUT)):
            np.testing.assert_array_equal(built, set_per_call, err_msg=name)
        for name, switched_off, direct in zip(("d_h", "h_h"), with_layout.get_ll(batch, False), without.get_ll(batch)):
            np.testing.assert_array_equal(switched_off, direct, err_msg=name)
        np.testing.assert_array_equal(with_layout.fill_global(batch), without.fill_global(batch, LAYOUT))
        np.testing.assert_array_equal(with_layout.fisher(batch, False), without.fisher(batch))
        np.testing.assert_array_equal(with_layout.fisher(batch), without.fisher(batch, LAYOUT))

    def test_replica_keeps_the_layout(self):
        case = self._case(layout=LAYOUT)
        twin = STFTGBComputations(*case.comp._ctor_args, **case.comp._ctor_kwargs)
        twin._TIME_NODE_TOLERANCE, twin._TIME_NODE_GUARD_BINS = LAYOUT.tolerance, LAYOUT.guard_bins
        twin.stft_comps = case.shim
        self.assertEqual((twin.time_node_degree, twin.time_node_panel_days), (LAYOUT.degree, LAYOUT.panel_days))
        twin.get_ll_stft(GB_PARAMS)
        d_h, h_h = case.get_ll(GB_PARAMS)
        np.testing.assert_array_equal(_host(twin.d_h_out), d_h)
        np.testing.assert_array_equal(_host(twin.h_h_out), h_h)

    def test_arguments(self):
        case = self._case(layout=LAYOUT)
        with self.assertRaises(ValueError):
            STFTGBComputations(None, 1.0, force_backend=self.backend_name, response="tdi_on_the_fly",
                               time_node_degree=4)
        with self.assertRaises(ValueError):
            case.comp.get_ll_stft(GB_PARAMS, time_nodes=True)
        # * Panels of one pass hold sixteen segments: fifteen nodes would put two on one segment.
        with self.assertRaises(ValueError):
            case.get_ll(GB_PARAMS, Layout(14, 16 / SEGMENTS_PER_DAY))
        with self.assertRaises(ValueError):
            self._case().comp.time_node_panels(GB_PARAMS)


@unittest.skipUnless(HAVE_STFT_GB, "requires the GBGPU STFT-GB build")
class TimeNodePeriodicWindowTest(TimeNodeTest):
    """The same on the periodic window."""

    use_sym_window = False


_CUDA = _cuda_backend_name() if HAVE_STFT_GB else None


@unittest.skipUnless(_CUDA, "requires a usable CUDA backend")
class TimeNodeGPUTest(TimeNodeTest):
    """The same on the CUDA backend, where the time-node tile builds 16 segments per pass and the direct tile 32."""

    backend_name = _CUDA
    exact_bound = GPU_RELATIVE_BOUND

    def test_gpu_matches_cpu(self):
        layout_cases = {"layout": (LAYOUT, 24), "every segment": (EVERY_SEGMENT, 32)}
        batch = np.stack([GB_PARAMS, GB_PARAMS_B, GB_PARAMS_C])
        for label, (layout, num_segments) in layout_cases.items():
            gpu, cpu = self._case(num_segments=num_segments), _TimeNodeCase(
                "cpu", num_segments=num_segments, use_sym_window=self.use_sym_window)
            with self.subTest(layout=label):
                for name, on_gpu, on_cpu in zip(("d_h", "h_h"), gpu.get_ll(batch, layout), cpu.get_ll(batch, layout)):
                    self.assert_close(on_gpu, on_cpu, GPU_RELATIVE_BOUND, name)
                self.assert_close(gpu.fill_global(batch, layout), cpu.fill_global(batch, layout), GPU_RELATIVE_BOUND,
                                  "fill_global")
                self.assert_fstat_close(gpu.fstat(batch, layout), cpu.fstat(batch, layout), GPU_RELATIVE_BOUND,
                                        "F-statistic")
                for name in ("node_start", "node_width", "uses_nodes"):
                    np.testing.assert_array_equal(gpu.panels(batch, layout)[name], cpu.panels(batch, layout)[name])
                self.assert_fisher_close(gpu.fisher(batch, layout), cpu.fisher(batch, layout), FISHER_GPU_BOUND,
                                         "analytic Fisher matrix")


if __name__ == "__main__":
    unittest.main()

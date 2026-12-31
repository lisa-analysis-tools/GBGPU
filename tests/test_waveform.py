"""The waveform of ``GBGPU``: its transform, and the methods that use it.

The reference is the response in the time domain, with a plain ``rfft`` over the whole observation.
"""

import unittest
import warnings

import numpy as np
from scipy.signal.windows import tukey

from gbgpu.gbgpu import GBGPU, num_slow_points
from gbgpu.utils.transform import sample_positions, transform_on_carrier, window_values
from gbgpu.utils.utility import AET
from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly
from lisatools.utils.constants import YRSID_SI

DT, NUM = 20.0, 2 * int(0.05 * YRSID_SI / 20.0)
T = NUM * DT
START = 0.3 * YRSID_SI


def power(x):
    return float(np.sum(np.abs(x) ** 2))


def relative_error(x, reference):
    """Squared difference over the squared reference."""
    return power(x - reference) / power(reference)


class TransformTest(unittest.TestCase):
    def setUp(self):
        self.n, self.T, self.carrier = 2**14, 1000.0, 3000

    def slow(self, t):
        """A function with a jump between its ends, for two sources and one channel."""
        x = t / self.T
        return np.stack([(1.0 + x) * np.exp(1j * (0.4 + 5.0 * x)), (1.0 - 0.6 * x**2) * np.exp(-7j * x)])[:, None]

    def reference(self):
        t = np.arange(self.n) * self.T / self.n
        return np.fft.fft(self.slow(t) * np.exp(2j * np.pi * self.carrier * t / self.T)) * self.T / self.n

    def test_against_the_transform_of_all_samples(self):
        reference = self.reference()
        slow = self.slow(self.T * sample_positions(128))
        for N in (32, 100, 128, 129, 1024):  # narrower and wider than the number of samples
            with self.subTest(N=N):
                out = transform_on_carrier(slow, self.n, self.T, N)
                self.assertEqual(out.shape, (2, 1, N))
                first = self.carrier - N // 2
                np.testing.assert_allclose(
                    out, reference[..., first : first + N], atol=1e-6 * np.abs(reference).max())

    def test_the_jump_matters(self):
        """A plain FFT of the same samples is much worse."""
        q = self.carrier
        plain = np.fft.fftshift(np.fft.fft(self.slow(np.arange(128) * self.T / 128)[0, 0])) * self.T / 128
        part = self.reference()[0, 0, q - 64 : q + 64]
        good = transform_on_carrier(
            self.slow(self.T * sample_positions(128)), self.n, self.T, 128)[0, 0]
        self.assertGreater(relative_error(plain, part), 1e4 * relative_error(good, part))

    def test_windows(self):
        i = np.arange(self.n) / (self.n - 1)
        np.testing.assert_allclose(window_values(i, "tukey", 0.3), tukey(self.n, 0.3), atol=1e-12)
        np.testing.assert_array_equal(window_values(i), 1.0)
        planck = window_values(i, "planck", 0.2)
        self.assertLess(planck[0], 1e-12)
        self.assertAlmostEqual(float(window_values(np.array([0.1]), "planck", 0.2)[0]), 0.5)
        np.testing.assert_allclose(planck, planck[::-1], atol=1e-9)
        np.testing.assert_array_equal(planck[(i >= 0.2) & (i <= 0.8)], 1.0)
        with self.assertRaises(KeyError):
            window_values(i, "hann", 0.1)


class WaveformTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = EqualArmlengthOrbits(
            dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
        cls.gb = GBGPU(orbits=cls.orbits, force_backend="cpu", t0=START)
        cls.params = np.array([
            [1e-22, 3.1234e-3, 3e-16, 0.0, 0.7, 0.4, 0.3, 1.4, 0.5],
            [2e-22, 11.777e-3, 4e-14, 1e-24, 5.1, 1.9, 2.3, 4.4, -0.9],
        ])

    def reference(self, row, tdi2=True, window=1.0):
        """X, Y, Z by ``rfft`` of the response in the time domain."""
        generation = "2nd generation" if tdi2 else "1st generation"
        grid = np.linspace(START, START + T, 16384)
        response = GBTDIonTheFly(
            grid, T, START, 1 / DT, 1, tdi_config=TDIConfig(generation, force_backend="cpu"),
            orbits=self.orbits, tdi_chan="XYZ", force_backend="cpu")
        row = row.copy()
        row[4] *= -1  # the sign of the phase in the time domain
        signal = response(*row[:, None], return_spline=True).eval_tdi(START + np.arange(NUM) * DT)[0]
        return np.fft.rfft(np.asarray(signal) * window) * DT

    def on_the_whole_grid(self, i):
        out = np.zeros((3, NUM // 2 + 1), dtype=complex)
        start = int(self.gb.start_inds[i])
        first, last = max(start, 0), min(start + self.gb.N, out.shape[1])
        out[:, first:last] = self.gb.XYZf[i][:, first - start : last - start]
        return out

    def test_against_the_time_domain(self):
        for tdi2 in (True, False):
            for i, row in enumerate(self.params):
                with self.subTest(tdi2=tdi2, source=i):
                    reference = self.reference(row, tdi2)
                    self.gb.run_wave(*row, T=T, dt=DT, tdi2=tdi2)
                    start = int(self.gb.start_inds[0])
                    near = reference[:, start : start + self.gb.N]
                    self.assertLess(relative_error(self.gb.XYZf[0], near), 1e-5)
                    self.gb.run_wave(*row, T=T, dt=DT, tdi2=tdi2, N=8192)
                    self.assertLess(relative_error(self.on_the_whole_grid(0), reference), 1e-4)

    def test_the_width_does_not_change_the_values(self):
        self.gb.run_wave(*self.params.T, T=T, dt=DT, tdi2=True)
        wide = [self.on_the_whole_grid(i) for i in range(2)]
        self.gb.run_wave(*self.params.T, T=T, dt=DT, tdi2=True, N=64)
        for i, start in enumerate(self.gb.start_inds):
            np.testing.assert_allclose(
                self.gb.XYZf[i], wide[i][:, start : start + 64], atol=1e-12 * np.abs(wide[i]).max())

    def test_window(self):
        for alpha in (0.1, 0.5):
            self.gb.run_wave(*self.params.T, T=T, dt=DT, tdi2=True, window="tukey", window_alpha=alpha)
            for i, row in enumerate(self.params):
                reference = self.reference(row, window=tukey(NUM, alpha))
                self.assertLess(relative_error(self.on_the_whole_grid(i), reference), 1e-5)
        with self.assertRaises(ValueError):
            self.gb.run_wave(*self.params.T, T=T, dt=DT, window_alpha=0.1)

    def test_orbits_that_only_cover_the_data(self):
        """The response reads the orbits before the first sample of the data, where there are none."""
        table = np.arange(START, START + T + 10.0, 10.0)
        orbits = EqualArmlengthOrbits(t_arr=table, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
        short = GBGPU(orbits=orbits, force_backend="cpu", t0=START)
        for gb in (short, self.gb):
            gb.run_wave(*self.params.T, T=T, dt=DT, tdi2=True)
        # a first or last sample that is lost would add a constant over all bins
        for a, b in zip(short.XYZf, self.gb.XYZf):
            self.assertLess(relative_error(a, b), 1e-7)

    def test_a_long_grid_in_parts(self):
        """A frequency that runs away needs more times than one call of the response takes."""
        row = self.params[1].copy()
        row[2] = 2000.0 / T**2  # 2000 bins
        self.gb.run_wave(*row, T=T, dt=DT, tdi2=True, N=8192)
        self.assertGreater(num_slow_points(row[1:2], row[2:3], row[3:4], T)[0], 2048)
        self.assertLess(relative_error(self.on_the_whole_grid(0), self.reference(row)), 1e-4)

    def test_scalars_and_the_phase(self):
        self.gb.run_wave(*self.params[0], T=T, dt=DT)
        one = self.gb.X.copy()
        self.assertEqual(one.shape, (1, self.gb.N))
        row = self.params[0].copy()
        row[4] += 0.5
        self.gb.run_wave(*row, T=T, dt=DT)
        np.testing.assert_allclose(self.gb.X, one * np.exp(0.5j), rtol=1e-6)
        with self.assertWarnsRegex(DeprecationWarning, "use_c_implementation"):
            self.gb.run_wave(*row, T=T, dt=DT, use_c_implementation=True)

    def test_number_of_times(self):
        year = YRSID_SI
        self.assertEqual(num_slow_points(np.array([1e-3]), np.array([0.0]), np.array([0.0]), 0.1 * year)[0], 32)
        few, many = num_slow_points(np.array([3e-3, 20e-3]), np.array([1e-17, 2e-13]), np.zeros(2), year)
        self.assertGreater(many, 2 * 2e-13 * year**2)  # the whole drift fits
        self.assertLess(few, many)


class LikelihoodTest(unittest.TestCase):
    """The inner products against the same sums over whole templates."""

    @classmethod
    def setUpClass(cls):
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
        cls.gb = GBGPU(orbits=orbits, force_backend="cpu", t0=START)
        rng = np.random.default_rng(5)
        n = 6
        cls.params = np.array([
            np.full(n, 1e-22), rng.uniform(4.0e-3, 4.001e-3, n), rng.uniform(0, 1e-15, n), np.zeros(n),
            rng.uniform(0, 6, n), rng.uniform(0.3, 2.8, n), rng.uniform(0, 3, n), rng.uniform(0, 6, n),
            rng.uniform(-1, 1, n)]).T
        cls.length = NUM // 2 + 1
        cls.rows = np.array([0, 1, 2, 2, 1, 0])
        shape = (3, 3, cls.length)  # rows, channels, bins
        cls.data = 1e-19 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        a = rng.normal(size=(3, 3, 3, cls.length)) + 1j * rng.normal(size=(3, 3, 3, cls.length))
        cls.noise = 1e38 * np.einsum("rack,rbck->rabk", a, a.conj())
        cls.settings = dict(T=T, dt=DT, tdi2=True)

    def templates(self, params, setup, N=None):
        self.gb.run_wave(*params.T, N=N, **self.settings)
        waves = self.gb.XYZf if setup == "XYZ" else self.gb.AETf[:, : len(setup)]
        out = np.zeros((len(params), len(setup), self.length), dtype=complex)
        for one, wave, start in zip(out, waves, self.gb.start_inds):
            one[:, start : start + self.gb.N] = wave
        return out

    def weights(self, setup):
        if setup == "XYZ":
            return self.noise
        return np.einsum("raak->rak", self.noise).real[:, : len(setup)]

    def inner(self, a, b, noise):
        if noise.ndim == 4:
            return 4.0 / T * np.einsum("nak,nabk,nbk->n", a.conj(), noise, b)
        return 4.0 / T * np.sum(a.conj() * noise * b, axis=(1, 2))

    def test_likelihood(self):
        self.gb.d_d = 3.0
        for setup in ("XYZ", "AET", "AE"):
            with self.subTest(setup=setup):
                h, w = self.templates(self.params, setup, N=512), self.weights(setup)[self.rows]
                data = self.data[:, : len(setup)]
                d_h, h_h = self.inner(data[self.rows], h, w), self.inner(h, h, w)
                like = self.gb.get_ll(
                    self.params, data, self.weights(setup), data_index=self.rows, noise_index=self.rows, N=512,
                    tdi_channel_setup=setup, **self.settings)
                np.testing.assert_allclose(self.gb.d_h, d_h, rtol=1e-9)
                np.testing.assert_allclose(like, -0.5 * (3.0 + h_h.real - 2 * d_h.real), rtol=1e-9)
                self.gb.get_ll(
                    self.params, data, self.weights(setup), data_index=self.rows, noise_index=self.rows, N=512,
                    tdi_channel_setup=setup, phase_maximize=True, **self.settings)
                np.testing.assert_allclose(self.gb.d_h, np.abs(d_h), rtol=1e-9)

    def test_part_of_the_band(self):
        """Data that start later, and end inside of the templates, as flat arrays."""
        self.gb.d_d = 0.0
        q = int(4.0005e-3 * T)
        cut = slice(q - 20, q + 30)
        data, noise = np.zeros_like(self.data), np.zeros_like(self.noise)
        data[..., cut], noise[..., cut] = self.data[..., cut], self.noise[..., cut]
        kwargs = dict(data_index=self.rows, noise_index=self.rows, tdi_channel_setup="XYZ", N=256, **self.settings)
        whole = self.gb.get_ll(self.params, data, noise, **kwargs)
        part = self.gb.get_ll(
            self.params, data[..., cut].ravel(), noise[..., cut].ravel(), data_length=50, start_freq_ind=q - 20, **kwargs)
        np.testing.assert_allclose(part, whole, rtol=1e-12)

    def test_swap(self):
        old, new = self.params, self.params[::-1].copy()
        a, b, w = self.templates(old, "XYZ", N=256), self.templates(new, "XYZ", N=256), self.noise[self.rows]
        d = self.data[self.rows]
        terms = [self.inner(*pair, w) for pair in ((d, a), (d, b), (a, a), (b, b), (a, b))]
        kwargs = dict(data_index=self.rows, noise_index=self.rows, tdi_channel_setup="XYZ", N=256, **self.settings)
        got = self.gb.swap_likelihood_difference(old, new, self.data, self.noise, **kwargs)
        d_a, d_b, a_a, b_b, a_b = terms
        np.testing.assert_allclose(got, -0.5 * (b_b + a_a - 2 * a_b - 2 * d_b + 2 * d_a).real, rtol=1e-8)
        np.testing.assert_allclose(self.gb.add_remove, a_b, rtol=1e-8)
        self.gb.swap_likelihood_difference(old, new, self.data, self.noise, phase_maximize=True, **kwargs)
        np.testing.assert_allclose((self.gb.d_h_add + self.gb.add_remove).real, np.abs(d_b + a_b), rtol=1e-8)

    def test_f_statistic(self):
        """The maximum over amplitude, phase, inclination and polarization, against the template there."""
        source = self.params[:1]
        data = self.templates(source, "XYZ")
        noise = 1e40 * np.eye(3)[:, :, None] * np.ones(self.length)
        value = self.gb.get_fstat_ll(
            source[:, [1, 2, 3, 7, 8]], data, noise[None], tdi_channel_setup="XYZ", **self.settings)
        d_d = 4.0 / T * 1e40 * power(data)
        np.testing.assert_allclose(value, d_d, rtol=1e-6)
        np.testing.assert_allclose(self.gb.A_max, source[:, 0], rtol=1e-5)

    def test_information_matrix(self):
        """Amplitude and phase have known elements, also with the tiny default step."""
        noise = np.array([1e40, 2e40, 3e40])[:, None] * np.ones(self.length)
        kwargs = dict(tdi_channel_setup="AET", N=256, **self.settings)
        h = self.templates(self.params, "AET", N=256)
        h_h = self.inner(h, h, noise[None]).real
        info = self.gb.information_matrix(self.params, noise, inds=np.array([0, 4]), **kwargs)
        np.testing.assert_allclose(info[:, 0, 0], h_h / self.params[:, 0] ** 2, rtol=1e-6)
        np.testing.assert_allclose(info[:, 1, 1], h_h, rtol=1e-3)
        np.testing.assert_allclose(info[:, 0, 1] / np.sqrt(info[:, 0, 0] * info[:, 1, 1]), 0.0, atol=1e-3)

        # A step of the frequency across the middle between two bins is a step like any other.
        row = np.repeat(self.params[:1], 2, axis=0)
        row[:, 1] = (12000.0 + np.array([0.3, 0.5])) / T
        aside, middle = self.gb.information_matrix(row, noise, inds=np.array([1]), eps=1e-10, **kwargs)[:, 0, 0]
        self.assertAlmostEqual(middle / aside, 1.0, delta=0.01)

    def test_global_template(self):
        for setup in ("XYZ", "AE"):
            h = self.templates(self.params, setup, N=256)
            factors = np.array([1.0, -1.0, 2.0, 0.5, 1.0, 3.0])
            expected = np.zeros((3, len(setup), self.length), dtype=complex)
            for row, factor, one in zip(self.rows, factors, h):
                expected[row] += factor * one
            got = np.zeros_like(expected)
            kwargs = dict(factors=factors, N=256, tdi_channel_setup=setup, **self.settings)
            self.gb.generate_global_template(self.params, self.rows, got, **kwargs)
            np.testing.assert_allclose(got, expected, atol=1e-12 * np.abs(expected).max())
            flat = np.zeros(got.size, dtype=complex)
            self.gb.generate_global_template(self.params, self.rows, flat, data_length=self.length, **kwargs)
            np.testing.assert_array_equal(flat, got.ravel())
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.gb.generate_global_template(self.params, self.rows, np.zeros((3, 3, 20), complex).T, **self.settings)

    def test_rows_on_several_devices(self):
        """The bookkeeping of several GPUs, with all the arrays on the CPU."""
        self.gb.d_d = 0.0
        kwargs = dict(data_index=self.rows, noise_index=self.rows, tdi_channel_setup="XYZ", N=256, **self.settings)
        one = self.gb.get_ll(self.params, self.data, self.noise, **kwargs)
        whole = np.zeros_like(self.data)
        self.gb.generate_global_template(self.params, self.rows, whole, tdi_channel_setup="XYZ", **self.settings)
        try:
            self.gb.gpus, owner = [0, 1], np.array([0, 0, 1])
            two = self.gb.get_ll(self.params, [self.data[:2].copy(), self.data[2:].copy()],
                                 [self.noise[:2].copy(), self.noise[2:].copy()], data_splits=owner, **kwargs)
            parts = [np.zeros_like(self.data[:2]), np.zeros_like(self.data[2:])]
            self.gb.generate_global_template(
                self.params, self.rows, parts, data_splits=owner, tdi_channel_setup="XYZ", **self.settings)
        finally:
            self.gb.gpus = None
        np.testing.assert_allclose(two, one, rtol=1e-12)
        np.testing.assert_array_equal(np.concatenate(parts), whole)


if __name__ == "__main__":
    unittest.main()

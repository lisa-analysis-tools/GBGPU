"""The abrupt start and end of the data in the frequency-domain kernels of ``GBFDComputations``.

The kernels transform few samples. The jump between the two ends is added in closed form. The reference
is the response in the time domain, with a plain ``rfft`` over the whole observation.
"""

import unittest

import numpy as np
from scipy.signal.windows import tukey

from gbgpu.gbcomps import GBFDComputations
from gbgpu.gbgpu import GBGPU
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly
from lisatools.utils.constants import YRSID_SI

DT, NUM = 20.0, 2 * int(0.05 * YRSID_SI / 20.0)
T, BINS = NUM * DT, NUM // 2 + 1
START = 0.3 * YRSID_SI
SOURCES = np.array([
    [1e-22, 3.1234e-3, 3e-16, 0.0, 0.7, 0.4, 0.3, 1.4, 0.5],
    [2e-22, 11.777e-3, 4e-14, 1e-24, 5.1, 1.9, 2.3, 4.4, -0.9],
])


class Holder:
    """One data set and one noise matrix on all frequencies."""

    def __init__(self, data, inverse_noise):
        self.linear_data_arr = [np.ascontiguousarray(data).ravel()]
        self.linear_psd_arr = [np.ascontiguousarray(inverse_noise).ravel()]
        self.acs_total_entries = 1


def relative_error(x, reference):
    """Squared difference over the squared reference."""
    return float(np.sum(np.abs(x - reference) ** 2) / np.sum(np.abs(reference) ** 2))


class ClosedEndsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = EqualArmlengthOrbits(
            dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")

    def comp(self, N=1024, generation="2nd generation", **kwargs):
        return GBFDComputations(
            FDSettings(BINS, 1 / T, force_backend="cpu"), START, N_sparse=N, orbits=self.orbits,
            tdi_config=TDIConfig(generation, force_backend="cpu"), force_backend="cpu", **kwargs)

    def template(self, source, N=1024, **kwargs):
        """The template on all frequencies, and the bins that it has."""
        out = np.zeros((1, 3, BINS), dtype=complex)
        self.comp(N, **kwargs).fill_global(source[None], out)
        middle = int(round(source[1] * T))
        return out[0], slice(middle - N // 2, middle + N // 2)

    def reference(self, source, generation="2nd generation", window=1.0):
        response = GBTDIonTheFly(
            np.linspace(START, START + T, 16384), T, START, 1 / DT, 1, orbits=self.orbits,
            tdi_config=TDIConfig(generation, force_backend="cpu"), tdi_chan="XYZ", force_backend="cpu")
        signal = response(*source[:, None], return_spline=True).eval_tdi(START + np.arange(NUM) * DT)[0]
        return np.fft.rfft(np.asarray(signal) * window) * DT

    def test_against_the_time_domain(self):
        for generation in ("1st generation", "2nd generation"):
            for i, source in enumerate(SOURCES):
                reference = self.reference(source, generation)
                for N in (256, 1024, 2048):
                    with self.subTest(generation=generation, source=i, N=N):
                        out, band = self.template(source, N, generation=generation)
                        # without the closed form: 6e-5 to 4e-3
                        self.assertLess(relative_error(out[:, band], reference[:, band]), 5e-6)

    def test_the_same_waveform_as_GBGPU(self):
        gb = GBGPU(orbits=self.orbits, force_backend="cpu", t0=START)
        for i, source in enumerate(SOURCES):
            with self.subTest(source=i):
                other = source.copy()
                other[4] *= -1  # the other sign of the phase
                gb.run_wave(*other, T=T, dt=DT, tdi2=True, N=1024)
                out, _ = self.template(source)
                start = int(gb.start_inds[0])
                self.assertLess(relative_error(out[:, start : start + 1024], gb.XYZf[0]), 1e-6)

    def test_a_taper_has_no_abrupt_ends(self):
        for i, source in enumerate(SOURCES):
            with self.subTest(source=i):
                reference = self.reference(source, window=tukey(NUM, 0.1))
                out, band = self.template(source, tukey_alpha=0.1)
                # the taper of the kernel follows the 1024 samples, not those of the data
                self.assertLess(relative_error(out[:, band], reference[:, band]), 5e-5)

    def test_likelihood_swap_and_gradient_have_the_same_ends(self):
        """All of them against sums over the templates of ``fill_global``."""
        rng = np.random.default_rng(4)
        noise = np.array([[1.0, -0.3, -0.2], [-0.3, 1.2, -0.3], [-0.2, -0.3, 0.9]])
        inverse_noise = np.tile(1e42 * noise[:, :, None], (1, 1, BINS))

        def product(a, b):
            return 4 / T * np.sum(np.einsum("ck,cdk,dk->k", a.conj(), inverse_noise, b)).real

        for i, source in enumerate(SOURCES):
            with self.subTest(source=i):
                comp = self.comp()
                other = source.copy()
                other[[0, 1, 4]] += [2e-23, 0.3 / T, 0.4]
                h, k = self.template(source)[0], self.template(other)[0]
                # the data have more points than the templates, as synthetic data have
                data = self.template(other, 2048)[0] + 1e-19 * rng.normal(size=(3, BINS, 2)) @ [1, 1j]
                holder, size = Holder(data, inverse_noise), product(h, h)

                comp.get_ll_fd(source[None], holder)
                np.testing.assert_allclose(comp.d_h_out[0], product(data, h), atol=1e-10 * size)
                np.testing.assert_allclose(comp.h_h_out[0], size, rtol=1e-10)

                swap = comp.get_swap_ll_fd(source[None], other[None], holder)[2:]
                expected = [product(*x) for x in ((data, h), (data, k), (h, h), (k, k), (h, k))]
                np.testing.assert_allclose(np.array(swap)[:, 0], expected, atol=1e-10 * size)

                steps = np.array([1e-26, 1e-12, 1e-19, 1e-26, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6])
                gradient = comp.get_ll_grad_fd(source[None], holder, param_eps=steps)[0]
                rows = np.concatenate([source + np.diag(steps), source - np.diag(steps)])
                up, down = comp.get_ll_fd(rows, holder).reshape(2, 9)
                np.testing.assert_allclose(gradient, (up - down) / (2 * steps), atol=1e-6 * size / steps.max(), rtol=1e-3)

"""GBGPU's Tukey window is the periodic W(i / N) in its Python and compiled paths.

FastGB samples the slow envelope at t_i = i T / N, so the time-domain window on that grid is the
periodic Tukey, ``scipy.signal.windows.tukey(N, alpha, sym=False)``. The symmetric W(i / (N - 1))
ends its taper a sample early and compresses the window by (N - 1) / N; a windowed render then
stops converging in N (mismatch ~3e-3 at N = 128, alpha 0.05, against ~2e-6 periodic).
"""

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # force CPU backend

import numpy as np
from scipy.signal.windows import tukey as scipy_tukey

from gbgpu.gbgpu import GBGPU
from lisatools.detector import EqualArmlengthOrbits

YEAR = 31558149.763545603
SOURCES = 16


def _to_host(array):
    return np.asarray(array.get() if hasattr(array, "get") else array)


class TukeyWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        orbits.configure(linear_interp_setup=True)
        cls.engine = GBGPU(orbits=orbits, force_backend="cpu")
        rng = np.random.default_rng(7)
        cls.params = [
            np.full(SOURCES, 1e-22),  # amplitude
            rng.uniform(3.0e-3, 4.0e-3, SOURCES),  # f0
            rng.uniform(0.0, 1e-16, SOURCES),  # fdot
            np.zeros(SOURCES),  # fddot
            rng.uniform(0.0, 2 * np.pi, SOURCES),  # phi0
            np.arccos(rng.uniform(-1.0, 1.0, SOURCES)),  # inclination
            rng.uniform(0.0, np.pi, SOURCES),  # polarisation
            rng.uniform(0.0, 2 * np.pi, SOURCES),  # longitude
            np.arcsin(rng.uniform(-1.0, 1.0, SOURCES)),  # latitude
        ]

    def _render(self, samples, alpha, compiled):
        self.engine.run_wave(
            *[param.copy() for param in self.params],
            N=samples,
            T=YEAR,
            dt=10.0,
            tdi2=True,
            tdi_channel_setup="XYZ",
            use_c_implementation=compiled,
            window="tukey",
            window_alpha=alpha,
        )
        return _to_host(self.engine.XYZf), _to_host(self.engine.start_inds)

    def test_python_window_is_periodic(self):
        for samples in (32, 128, 129, 2048):
            for alpha in (0.05, 0.2):
                with self.subTest(samples=samples, alpha=alpha):
                    window = _to_host(self.engine._get_window_array(1, alpha, samples))
                    np.testing.assert_allclose(
                        window, scipy_tukey(samples, alpha, sym=False), rtol=0, atol=1e-13
                    )

    def test_compiled_window_equals_python(self):
        for alpha in (0.05, 0.2):
            with self.subTest(alpha=alpha):
                compiled, compiled_start = self._render(128, alpha, compiled=True)
                python, python_start = self._render(128, alpha, compiled=False)
                np.testing.assert_array_equal(compiled_start, python_start)
                self.assertLess(
                    np.linalg.norm(compiled - python) / np.linalg.norm(python), 1e-10
                )

    def test_windowed_render_converges_in_samples(self):
        alpha = 0.05
        reference, reference_start = self._render(2048, alpha, compiled=True)
        coarse, coarse_start = self._render(128, alpha, compiled=True)

        # Place each coarse render on its reference's bins before comparing.
        placed = np.zeros_like(reference)
        for source in range(SOURCES):
            offset = int(coarse_start[source]) - int(reference_start[source])
            placed[source, :, offset : offset + coarse.shape[-1]] = coarse[source]
        mismatch = np.sum(np.abs(placed - reference) ** 2, axis=(1, 2)) / np.sum(
            np.abs(reference) ** 2, axis=(1, 2)
        )

        self.assertLess(mismatch.max(), 1e-4)


if __name__ == "__main__":
    unittest.main()

"""The reference phase convention and ``flip_ref_phase`` (issue #32)."""

import unittest

import numpy as np
from lisatools.detector import EqualArmlengthOrbits
from lisatools.utils.constants import YRSID_SI

from gbgpu.gbgpu import GBGPU

KW = dict(N=256, T=YRSID_SI, dt=10.0, tdi2=True)


def row(phi0=0.7, iota=0.4, psi=0.3):
    return np.array([[1e-22, 2e-3, 1e-17, 0.0, phi0, iota, psi, 0.4, 0.5]])


class RefPhaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        orbits.configure(linear_interp_setup=True)
        cls.plain = GBGPU(orbits=orbits, force_backend="cpu")
        cls.flipped = GBGPU(orbits=orbits, force_backend="cpu", flip_ref_phase=True)

    @staticmethod
    def wave(gb, params):
        gb.run_wave(*params.T, **KW)
        return gb.XYZf[0].copy()

    def test_phase_sign(self):
        h0 = self.wave(self.plain, row(phi0=0.0))
        tolerance = dict(rtol=0, atol=1e-6 * np.abs(h0).max())
        np.testing.assert_allclose(self.wave(self.plain, row(phi0=0.7)), h0 * np.exp(0.7j), **tolerance)
        np.testing.assert_allclose(self.wave(self.flipped, row(phi0=0.7)), h0 * np.exp(-0.7j), **tolerance)

    def test_face_on_combination(self):
        a, b = row(phi0=0.7, iota=0.0), row(phi0=0.7 + 0.4, iota=0.0, psi=0.3 - 0.2)
        one = self.wave(self.plain, a)
        np.testing.assert_allclose(one, self.wave(self.plain, b), rtol=0, atol=1e-6 * np.abs(one).max())
        self.assertGreater(
            np.abs(self.wave(self.flipped, a) - self.wave(self.flipped, b)).max(),
            0.1 * np.abs(self.wave(self.flipped, a)).max(),
        )

    def test_caller_array_is_not_changed(self):
        params = row()
        self.wave(self.flipped, params)
        self.flipped.d_d = 0.0
        n = int(YRSID_SI / 10.0) // 2 + 1
        self.flipped.get_ll(params, np.zeros((2, n), dtype=complex), np.ones((2, n)), **KW)
        np.testing.assert_array_equal(params, row())

    def test_information_matrix(self):
        n = int(YRSID_SI / 10.0) // 2 + 1
        info = {}
        for name, gb, phi0 in (("plain", self.plain, -0.7), ("flipped", self.flipped, 0.7)):
            params = row(phi0=phi0)
            info[name] = gb.information_matrix(
                params, np.ones((3, 3, n)) * np.eye(3)[:, :, None], inds=np.array([4, 5, 6]),
                eps=1e-4, data_length=n, tdi_channel_setup="XYZ", **KW,
            )[0]
            np.testing.assert_array_equal(params, row(phi0=phi0))
        # The same waveform; a step up in phi0 is a step down in the other convention.
        sign = np.array([-1.0, 1.0, 1.0])
        scale = np.abs(info["plain"]).max()
        np.testing.assert_allclose(
            info["flipped"] / scale, info["plain"] * np.outer(sign, sign) / scale, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()

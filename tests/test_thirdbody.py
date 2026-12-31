import numpy as np
import time

import unittest

try:
    import cupy as cp

    gpu_available = True

except (ImportError, ModuleNotFoundError) as e:
    import numpy as xp

    gpu_available = False

from gbgpu.thirdbody import GBGPUThirdBody

from lisatools.utils.constants import *
from lisatools.detector import EqualArmlengthOrbits


class WaveformTest(unittest.TestCase):
    def test_ecc_third_body(self):
        xp = cp if gpu_available else np
        dt = 15.0
        Tobs = 1.0 * YRSID_SI
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)
        force_backend = "gpu" if gpu_available else "cpu"
        gb = GBGPUThirdBody(orbits=orbits, force_backend=force_backend)

        N = int(256)
        num_bin = 10
        amp = 1e-22  # amplitude
        f0 = 2e-3  # f0
        fdot = 1e-14  # fdot
        fddot = 0.0
        phi0 = 0.1  # initial phase
        iota = 0.2  # inclination
        psi = 0.3  # polarization angle
        lam = 0.4  # ecliptic longitude
        beta_sky = 0.5  # ecliptic latitude
        A2 = 19.5
        varpi = 0.4
        e2 = 0.3
        P2 = 0.5
        T2 = 0.3

        amp_in = np.full(num_bin, amp)
        f0_in = np.full(num_bin, f0)
        fdot_in = np.full(num_bin, fdot)
        fddot_in = np.full(num_bin, fddot)
        phi0_in = np.full(num_bin, phi0)
        iota_in = np.full(num_bin, iota)
        psi_in = np.full(num_bin, psi)
        lam_in = np.full(num_bin, lam)
        beta_sky_in = np.full(num_bin, beta_sky)
        A2_in = np.full(num_bin, A2)
        P2_in = np.full(num_bin, P2)
        varpi_in = np.full(num_bin, varpi)
        e2_in = np.full(num_bin, e2)
        T2_in = np.full(num_bin, T2)

        gb.run_wave(
            amp_in,
            f0_in,
            fdot_in,
            fddot_in,
            phi0_in,
            iota_in,
            psi_in,
            lam_in,
            beta_sky_in,
            A2_in,
            varpi_in,
            e2_in,
            P2_in,
            T2_in,
            N=N,
            dt=dt,
            T=Tobs,
        )

        """n2_in = 2 * np.pi / (P2_in * YEAR)
        N_integrate1 = 10000
        xi_test1 = xp.linspace(0.0, Tobs, N_integrate1)[None, None, :]
        input_tuple1 = (
            (
                xp.asarray(f0_in[:1]), 
                xp.asarray(fdot_in[:1]), 
                xp.asarray(fddot_in[:1])
            ) 
            + (
                xp.asarray(A2_in[:1]), 
                xp.asarray(varpi_in[:1]), 
                xp.asarray(e2_in[:1]), 
                xp.asarray(n2_in[:1]), 
                xp.asarray(T2_in[:1])
            ) + (xi_test1[:, :, 1:], xi_test1[:, :, :-1])
        )
        int_step1 = xp.cumsum(gb.parab_step_ET(*input_tuple1), axis=-1)

        N_integrate2 = 256
        xi_test2 = xp.linspace(0.0, Tobs, N_integrate2)[None, None, :]
        input_tuple2 = (
            (
                xp.asarray(f0_in[:1]), 
                xp.asarray(fdot_in[:1]), 
                xp.asarray(fddot_in[:1])
            ) 
            + (
                xp.asarray(A2_in[:1]), 
                xp.asarray(varpi_in[:1]), 
                xp.asarray(e2_in[:1]), 
                xp.asarray(n2_in[:1]), 
                xp.asarray(T2_in[:1])
            ) + (xi_test2[:, :, 1:], xi_test2[:, :, :-1])
        )
        int_step2 = xp.cumsum(gb.parab_step_ET(*input_tuple2), axis=-1)
        import matplotlib.pyplot as plt
        plt.plot(xi_test1.squeeze().get()[1:], int_step1.squeeze().get())
        plt.plot(xi_test2.squeeze().get()[1:], int_step2.squeeze().get(), ls="--")
        plt.savefig("plot1.png")
        breakpoint()"""
        
        for i in range(len(gb.X)):
            self.assertFalse(xp.any(xp.isnan(gb.X[i])))
            self.assertFalse(xp.any(xp.isnan(gb.A[i])))
            self.assertFalse(xp.any(xp.isnan(gb.E[i])))

            self.assertFalse(xp.any(xp.isinf(gb.X[i])))
            self.assertFalse(xp.any(xp.isinf(gb.A[i])))
            self.assertFalse(xp.any(xp.isinf(gb.E[i])))


class SignTest(unittest.TestCase):
    def test_a_constant_velocity_is_a_shift_of_the_frequency(self):
        """The phase and the frequency of the third body have the same sign."""
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
        gb = GBGPUThirdBody(orbits=orbits, force_backend="cpu")
        velocity, settings = 2000.0, dict(T=YRSID_SI, dt=15.0, N=256)
        f0 = 94674.6 / YRSID_SI  # 3 mHz; the shift is 0.63 bins and keeps the carrier bin
        rest = [0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        # a circular outer orbit of a million years, seen at its largest velocity
        gb.run_wave(1e-22, f0, *rest, velocity, np.pi / 2, 0.0, 1e6, 0.0, **settings)
        moving, start = gb.X.copy(), gb.start_inds.copy()
        gb.run_wave(1e-22, f0 * (1 + velocity / C_SI), *rest, 0.0, np.pi / 2, 0.0, 1e6, 0.0, **settings)
        np.testing.assert_array_equal(start, gb.start_inds)
        np.testing.assert_allclose(moving, gb.X, atol=1e-3 * np.abs(gb.X).max())


class FrequencyDerivativesTest(unittest.TestCase):
    """get_f_derivatives: the frequency with the third body, and its first two derivatives."""

    f0, fdot, fddot = np.array([3e-3, 8e-3]), np.array([1e-16, 5e-15]), np.array([1e-28, 2e-26])
    A2, varpi, P2, T2 = np.array([2e4, 5e3]), np.array([0.4, 2.0]), np.array([0.8, 0.5]), np.array([0.3, 0.1])
    middle = np.array([0.0, 0.13, 0.42, 0.9]) * YRSID_SI
    eps = 2e4

    def setUp(self):
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
        self.gb = GBGPUThirdBody(orbits=orbits, force_backend="cpu")
        self.t = np.tile(self.middle[:, None] + np.array([-self.eps, 0.0, self.eps]), (2, 1, 1))

    def test_circular_outer_orbit(self):
        """Against the derivatives by hand of (f0 + fdot t + fddot t^2 / 2) (1 + v / c)."""
        f0, fdot, fddot, A2, varpi, P2, T2 = (
            x[:, None] for x in (self.f0, self.fdot, self.fddot, self.A2, self.varpi, self.P2, self.T2))
        t, n = self.middle, 2 * np.pi / (P2 * YRSID_SI)
        angle, size = n * (t - T2 * YRSID_SI) + varpi, A2 / C_SI
        g, dg = f0 + fdot * t + fddot * t**2 / 2, fdot + fddot * t
        shift, dshift, ddshift = 1 + size * np.sin(angle), size * n * np.cos(angle), -size * n**2 * np.sin(angle)
        expected = g * shift, dg * shift + g * dshift, fddot * shift + 2 * dg * dshift + g * ddshift

        source = self.f0, self.fdot, self.fddot, self.A2, self.varpi, np.zeros(2), self.P2, self.T2
        found = self.gb.get_f_derivatives(*source, t=self.t, eps=self.eps)
        at_start = self.gb.get_f_derivatives(*source)
        for order, tolerance in enumerate((1e-12, 1e-3, 1e-3)):
            self.assertEqual(found[order].shape, (2, 4))
            self.assertEqual(at_start[order].shape, (2, 1))
            for i in range(2):
                size = np.abs(expected[order][i]).max()
                np.testing.assert_allclose(found[order][i], expected[order][i], rtol=0, atol=tolerance * size)
                np.testing.assert_allclose(at_start[order][i], expected[order][i, :1], rtol=0, atol=tolerance * size)

    def test_eccentric_outer_orbit_agrees_with_the_phase_of_the_waveform(self):
        """The same parameters, in the same units, as the third body in run_wave."""
        third = self.A2, self.varpi, np.array([0.6, 0.3]), self.P2, self.T2
        f, _, _ = self.gb.get_f_derivatives(self.f0, self.fdot, self.fddot, *third, t=self.t, eps=self.eps)
        prepared = self.gb.prepare_additional_args(*third)
        t = np.tile(np.linspace(0.0, YRSID_SI, 20001), (2, 1, 1))
        phase = self.gb.add_to_phasing(np.zeros_like(t), self.f0, self.fdot, self.fddot, t, *prepared)
        shift = np.gradient(phase[:, 0], t[0, 0], axis=-1) / (2 * np.pi)
        for i in range(2):
            alone = self.f0[i] + self.fdot[i] * self.middle + self.fddot[i] * self.middle**2 / 2
            expected = np.interp(self.middle[1:], t[0, 0], shift[i])
            np.testing.assert_allclose((f[i] - alone)[1:], expected, rtol=0, atol=1e-4 * np.abs(shift[i]).max())

    def test_without_a_third_body(self):
        """Nothing is left but the binary's own drift; numbers and lists are fine as input."""
        f, fdot, fddot = self.gb.get_f_derivatives(3e-3, 1e-14, 2e-24, 0, 0.4, 0.3, 0.8, 0, t=[[[-1e6, 0.0, 1e6]]], eps=1e6)
        np.testing.assert_allclose([f[0, 0], fdot[0, 0], fddot[0, 0]], [3e-3, 1e-14, 2e-24], rtol=1e-4)


class AccelerationTest(unittest.TestCase):
    """get_aLOS: the derivative of the line-of-sight velocity."""

    A2, varpi, P2 = np.array([2e4, 5e3]), np.array([0.4, 2.0]), np.array([0.8, 0.5])
    T2 = np.array([0.3, 0.1]) * YRSID_SI
    t = np.tile(np.linspace(0.0, 2.0, 1001) * YRSID_SI, (2, 1, 1))

    def setUp(self):
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
        self.gb = GBGPUThirdBody(orbits=orbits, force_backend="cpu")

    def assert_close(self, found, expected, tolerance):
        """Relative to the largest acceleration of each binary."""
        self.assertEqual(found.shape, expected.shape)
        size = np.abs(expected).max(axis=(1, 2))
        np.testing.assert_array_less(np.abs(found - expected).max(axis=(1, 2)) / size, tolerance)

    def test_circular_outer_orbit(self):
        """Against the derivative by hand of A2 sin(n (t - T2) + varpi)."""
        A2, varpi, P2, T2 = (x[:, None, None] for x in (self.A2, self.varpi, self.P2, self.T2))
        n = 2 * np.pi / (P2 * YRSID_SI)
        expected = A2 * n * np.cos(n * (self.t - T2) + varpi)
        found = self.gb.get_aLOS(self.A2, self.varpi, np.zeros(2), self.P2, self.T2, self.t)
        self.assert_close(found, expected, 1e-10)

    def test_the_default_is_the_limit_of_small_steps(self):
        """Central differences come close to it with the square of the step."""
        for e2 in (1e-3, 0.3, 0.7):
            source = self.A2, self.varpi, np.full(2, e2), self.P2, self.T2, self.t
            exact = self.gb.get_aLOS(*source)
            size = np.abs(exact).max()
            apart = [np.abs(self.gb.get_aLOS(*source, eps=eps) - exact).max() / size for eps in (4e4, 2e4, 1e4)]
            self.assertLess(apart[2], 1e-3)
            np.testing.assert_allclose([apart[0] / apart[1], apart[1] / apart[2]], 4.0, rtol=0.05)

    def test_a_given_step_is_a_central_difference(self):
        e2, n2, eps = np.full(2, 0.3), 2 * np.pi / (self.P2 * YRSID_SI), 3e4
        up, down = (self.gb.get_vLOS(self.t + x, self.A2, self.varpi, e2, n2, self.T2) for x in (eps, -eps))
        found = self.gb.get_aLOS(self.A2, self.varpi, e2, self.P2, self.T2, self.t, eps)
        np.testing.assert_array_equal(found, (up - down) / (2 * eps))

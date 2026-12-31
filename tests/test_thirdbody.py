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

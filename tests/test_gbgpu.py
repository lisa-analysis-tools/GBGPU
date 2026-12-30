import numpy as np
import time

import unittest

try:
    import cupy as cp

    cp.cuda.runtime.setDevice(0)
    gpu_available = True

except (ImportError, ModuleNotFoundError) as e:
    import numpy as xp

    gpu_available = False

from gbgpu.gbgpu import GBGPU
from lisatools.utils.constants import *
from lisatools.utils.utility import asnumpy

import sys

sys.path.append(np.__file__[:-17])
from lisatools.detector import EqualArmlengthOrbits

class WaveformTest(unittest.TestCase):
    def test_circ(self):
        xp = cp if gpu_available else np
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)

        # TODO: improve this
        force_backend = "gpu" if gpu_available else "cpu"
        gb = GBGPU(orbits=orbits, force_backend=force_backend)

        dt = 15.0
        N = None
        Tobs = 0.95 * YRSID_SI
        num_bin = 10
        amp = 1e-22  # amplitude
        f0 = 2e-3  # f0
        fdot = 1e-18  # fdot
        fddot = 0.0
        phi0 = 0.1  # initial phase
        iota = 0.2  # inclination
        psi = 0.3  # polarization angle
        lam = 0.4  # ecliptic longitude
        beta_sky = 0.5  # ecliptic latitude

        amp_in = np.full(num_bin, amp)
        f0_in = np.full(num_bin, f0)
        fdot_in = np.full(num_bin, fdot)
        fddot_in = np.full(num_bin, fddot)
        phi0_in = np.full(num_bin, phi0)
        iota_in = np.full(num_bin, iota)
        psi_in = np.full(num_bin, psi)
        lam_in = np.full(num_bin, lam)
        beta_sky_in = np.full(num_bin, beta_sky)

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
            N=N,
            dt=dt,
            T=Tobs,
        )

        for i in range(len(gb.X)):
            self.assertFalse(xp.any(xp.isnan(gb.X[i])))
            self.assertFalse(xp.any(xp.isnan(gb.A[i])))
            self.assertFalse(xp.any(xp.isnan(gb.E[i])))

            self.assertFalse(xp.any(xp.isinf(gb.X[i])))
            self.assertFalse(xp.any(xp.isinf(gb.A[i])))
            self.assertFalse(xp.any(xp.isinf(gb.E[i])))

    def test_likelihood(self):
        xp = cp if gpu_available else np
        dt = 15.0
        Tobs = 0.95 * YRSID_SI
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)

        force_backend = "gpu" if gpu_available else "cpu"
        gb = GBGPU(orbits=orbits, force_backend=force_backend)
        gb.d_d = 0.0

        N = int(256)
        num_bin = 1000
        amp = 1e-22  # amplitude
        f0 = 2e-3  # f0
        fdot = 1e-14  # fdot
        fddot = 0.0
        phi0 = 0.1  # initial phase
        iota = 0.2  # inclination
        psi = 0.3  # polarization angle
        lam = 0.4  # ecliptic longitude
        beta_sky = 0.5  # ecliptic latitude

        amp_in = np.full(num_bin, amp)
        f0_in = np.full(num_bin, f0)
        fdot_in = np.full(num_bin, fdot)
        fddot_in = np.full(num_bin, fddot)
        phi0_in = np.full(num_bin, phi0)
        iota_in = np.full(num_bin, iota)
        psi_in = np.full(num_bin, psi)
        lam_in = np.full(num_bin, lam)
        beta_sky_in = np.full(num_bin, beta_sky)

        length = int(Tobs / dt)

        freqs = np.fft.rfftfreq(length, dt)
        data_stream_length = len(freqs)

        # one inverse noise weight per channel and frequency
        noise_factor = xp.ones((2, data_stream_length), dtype=np.float64)

        A_inj, E_inj = gb.inject_signal(
            amp,
            f0,
            fdot,
            fddot,
            phi0,
            iota,
            psi,
            lam,
            beta_sky,
            N=N,
            dt=dt,
            T=Tobs,
        )
        data = xp.asarray([A_inj, E_inj])

        params = np.array(
            [
                amp_in,
                f0_in,
                fdot_in,
                fddot_in,
                phi0_in,
                iota_in,
                psi_in,
                lam_in,
                beta_sky_in,
            ]
        )

        params = xp.asarray(params.T)  # one row per binary
        like = gb.get_ll(
            params,
            data,
            noise_factor,
            N=N,
            dt=dt,
            T=Tobs,
        )

        # The data are the template, and <d|d> is left out: the result is <h|h> / 2.
        h_h = 4.0 / Tobs * float(xp.sum(xp.abs(data) ** 2))
        np.testing.assert_allclose(asnumpy(like), 0.5 * h_h, rtol=1e-6)

        # A list means one array per GPU, not one per channel.
        with self.assertRaisesRegex(ValueError, "channels"):
            gb.get_ll(params, list(data), list(noise_factor), N=N, dt=dt, T=Tobs,
                      data_length=data_stream_length)

    def test_information_matrix(self):
        xp = cp if gpu_available else np
        dt = 15.0
        Tobs = 0.95 * YRSID_SI
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)

        force_backend = "gpu" if gpu_available else "cpu"
        gb = GBGPU(orbits=orbits, force_backend=force_backend)
        gb.d_d = 0.0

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

        amp_in = np.full(num_bin, amp)
        f0_in = np.full(num_bin, f0)
        fdot_in = np.full(num_bin, fdot)
        fddot_in = np.full(num_bin, fddot)
        phi0_in = np.full(num_bin, phi0)
        iota_in = np.full(num_bin, iota)
        psi_in = np.full(num_bin, psi)
        lam_in = np.full(num_bin, lam)
        beta_sky_in = np.full(num_bin, beta_sky)

        length = int(Tobs / dt)

        freqs = np.fft.rfftfreq(length, dt)
        data_stream_length = len(freqs)

        params = np.array(
            [
                amp_in,
                f0_in,
                fdot_in,
                fddot_in,
                phi0_in,
                iota_in,
                psi_in,
                lam_in,
                beta_sky_in,
            ]
        )

        inds = np.array([0, 1, 2, 4, 5, 6, 7, 8])

        # one inverse noise weight per channel and frequency
        psd = xp.ones(2 * data_stream_length, dtype=np.float64)

        info_matrix = gb.information_matrix(
            xp.asarray(params.T),
            psd,
            data_length=data_stream_length,
            easy_central_difference=False,
            eps=1e-9,
            inds=inds,
            N=1024,
            dt=dt,
            T=Tobs,
        )

        info_matrix = asnumpy(info_matrix)
        self.assertEqual(info_matrix.shape, (num_bin, len(inds), len(inds)))
        np.testing.assert_allclose(
            info_matrix, info_matrix.transpose(0, 2, 1), rtol=1e-10
        )
        self.assertTrue(np.all(np.diagonal(info_matrix, axis1=1, axis2=2) > 0.0))

        # The template is linear in the amplitude: that element is <h|h> / amp^2.
        A, E = gb.inject_signal(
            amp, f0, fdot, fddot, phi0, iota, psi, lam, beta_sky, N=1024, dt=dt, T=Tobs
        )
        h_h = 4.0 / Tobs * float(xp.sum(xp.abs(A) ** 2 + xp.abs(E) ** 2))
        np.testing.assert_allclose(info_matrix[:, 0, 0], h_h / amp**2, rtol=1e-6)

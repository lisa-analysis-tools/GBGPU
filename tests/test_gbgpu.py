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

        data = [
            1e-24 * xp.ones(data_stream_length, dtype=np.complex128),
            1e-24 * xp.ones(data_stream_length, dtype=np.complex128),
        ]

        noise_factor = [
            xp.ones(data_stream_length, dtype=np.float64),
            xp.ones(data_stream_length, dtype=np.float64),
        ]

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

        like = gb.get_ll(
            params,
            data,
            noise_factor,
            N=N,
            dt=dt,
            T=Tobs,
        )

        self.assertFalse(np.any(np.isnan(like)))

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

        info_matrix = gb.information_matrix(
            params,
            easy_central_difference=False,
            eps=1e-9,
            inds=inds,
            N=1024,
            dt=dt,
            T=Tobs,
        )

        cov = np.linalg.pinv(info_matrix)
        self.assertFalse(np.any(np.isnan(cov)))

    def test_fast_matches_legacy_and_single_binary(self):
        xp = cp if gpu_available else np
        dt = 15.0
        Tobs = 0.95 * YRSID_SI
        force_backend = "gpu" if gpu_available else "cpu"
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)
        gb = GBGPU(orbits=orbits, force_backend=force_backend)

        rng = np.random.default_rng(1234)
        for num_bin in (1, 16):
            amp = np.full(num_bin, 1e-22)
            f0 = rng.uniform(1.5e-3, 4.0e-3, num_bin)
            fdot = rng.uniform(1e-18, 1e-15, num_bin)
            fddot = rng.uniform(-1e-26, 1e-26, num_bin)
            phi0 = rng.uniform(0.0, 2.0 * np.pi, num_bin)
            iota = rng.uniform(0.1, np.pi - 0.1, num_bin)
            psi = rng.uniform(0.0, np.pi, num_bin)
            lam = rng.uniform(0.0, 2.0 * np.pi, num_bin)
            beta_sky = rng.uniform(-1.0, 1.0, num_bin)

            N = 128
            gb.run_wave(
                amp, f0, fdot, fddot, phi0, iota, psi, lam, beta_sky,
                N=N, dt=dt, T=Tobs, tdi2=False,
            )
            A_fast = gb.A.copy()
            E_fast = gb.E.copy()
            X_fast = gb.X.copy()
            start_fast = gb.start_inds.copy()

            # Compare against legacy _construct_slow_part + _computeXYZ path
            N_obs = int(Tobs / dt)
            T_adj = N_obs * dt
            fstar = C_SI / (gb.orbits.armlength * 2.0 * np.pi)
            amp_g = xp.asarray(amp)
            f0_g = xp.asarray(f0)
            fdot_g = xp.asarray(fdot)
            fddot_g = xp.asarray(fddot)
            phi0_g = xp.asarray(phi0)
            iota_g = xp.asarray(iota)
            psi_g = xp.asarray(psi)
            lam_g = xp.asarray(lam)
            theta_g = xp.asarray(0.5 * np.pi - beta_sky)
            cosi = xp.cos(iota_g)
            cosps, sinps = xp.cos(2.0 * psi_g), xp.sin(2.0 * psi_g)
            Ap = amp_g * (1.0 + cosi * cosi)
            Ac = -2.0 * amp_g * cosi
            DP = Ap * cosps - 1.0j * Ac * sinps
            DC = -Ap * sinps - 1.0j * Ac * cosps
            sinth, costh = xp.sin(theta_g), xp.cos(theta_g)
            sinph, cosph = xp.sin(lam_g), xp.cos(lam_g)
            u = xp.array([costh * cosph, costh * sinph, -sinth]).T[:, None, :]
            v = xp.array([sinph, -cosph, xp.zeros_like(cosph)]).T[:, None, :]
            k = xp.array([-sinth * cosph, -sinth * sinph, -costh]).T[:, None, :]
            eplus = xp.matmul(v.transpose(0, 2, 1), v) - xp.matmul(u.transpose(0, 2, 1), u)
            ecross = xp.matmul(u.transpose(0, 2, 1), v) + xp.matmul(v.transpose(0, 2, 1), u)
            tm = xp.linspace(0.0, T_adj, num=N, endpoint=False)
            Ps = gb._spacecraft(tm)
            Gs_leg, q_leg = gb._construct_slow_part(
                T_adj, gb.orbits.armlength, Ps, tm,
                f0_g, fdot_g, fddot_g, fstar, phi0_g, k, DP, DC, eplus, ecross,
            )
            XYZ_leg, f_min_leg = gb._computeXYZ(
                T_adj, Gs_leg, f0_g, fdot_g, fddot_g, fstar, amp_g, q_leg, tm
            )
            XYZ_leg *= 0.5 * T_adj / N
            A_leg = (XYZ_leg[:, 2] - XYZ_leg[:, 0]) / np.sqrt(2.0)
            E_leg = (XYZ_leg[:, 0] - 2.0 * XYZ_leg[:, 1] + XYZ_leg[:, 2]) / np.sqrt(6.0)
            start_leg = xp.round(f_min_leg * T_adj).astype(int)

            for got, ref in ((A_fast, A_leg), (E_fast, E_leg), (X_fast, XYZ_leg[:, 0])):
                rel = float(xp.max(xp.abs(got - ref)) / xp.max(xp.abs(ref)))
                self.assertLess(rel, 1e-13)
            self.assertTrue(bool(xp.all(start_fast == start_leg)))

        # Verify fused kernel across TDI-2 and larger power-of-2 sizes (N=512, 1024)
        for N_large in (512, 1024):
            gb.run_wave(
                amp, f0, fdot, fddot, phi0, iota, psi, lam, beta_sky,
                N=N_large, dt=dt, T=Tobs, tdi2=True,
            )
            self.assertFalse(bool(xp.any(xp.isnan(gb.A))))
            self.assertFalse(bool(xp.any(xp.isnan(gb.E))))

        # Verify orbit cache hit and invalidation
        self.assertGreaterEqual(len(gb._orbit_cache), 1)
        gb.clear_orbit_cache()
        self.assertEqual(len(gb._orbit_cache), 0)

    def test_get_ll_bounds_return_gpu_and_edge_cases(self):
        xp = cp if gpu_available else np
        dt = 15.0
        Tobs = 0.95 * YRSID_SI
        force_backend = "gpu" if gpu_available else "cpu"
        orbits = EqualArmlengthOrbits(use_gpu=gpu_available)
        orbits.configure(linear_interp_setup=True)
        gb = GBGPU(orbits=orbits, force_backend=force_backend)
        gb.d_d = 10.0

        N = 64
        num_bin = 4
        params = np.array([
            np.full(num_bin, 1e-22),
            np.array([2.0e-3, 2.00001e-3, 2.00002e-3, 2.00003e-3]),
            np.full(num_bin, 1e-16),
            np.zeros(num_bin),
            np.full(num_bin, 0.2),
            np.full(num_bin, 0.4),
            np.full(num_bin, 0.3),
            np.full(num_bin, 1.1),
            np.full(num_bin, 0.25),
        ])

        # Short data slice intentionally clipping templates at both lower & upper edges
        gb.run_wave(*params, N=N, dt=dt, T=Tobs)
        s_min = int(gb.start_inds.min())
        start_freq_ind = s_min + N // 2  # clips lower half of first binary
        data_len = N  # clips upper half of higher-f binaries

        rng = np.random.default_rng(99)
        # Distinct numbers of 2D data streams (3) vs PSD streams (2)
        dA = xp.asarray((rng.standard_normal((3, data_len)) + 1j * rng.standard_normal((3, data_len))) * 1e-22)
        dE = xp.asarray((rng.standard_normal((3, data_len)) + 1j * rng.standard_normal((3, data_len))) * 1e-22)
        pA = xp.asarray(np.full((2, data_len), 1e-40, dtype=np.float64))
        pE = xp.asarray(np.full((2, data_len), 1e-40, dtype=np.float64))
        d_idx = xp.asarray(np.array([0, 1, 2, 1], dtype=np.int32))
        n_idx = xp.asarray(np.array([0, 1, 0, 1], dtype=np.int32))

        ll_cpu = gb.get_ll(
            params, [dA, dE], [pA, pE],
            start_freq_ind=start_freq_ind,
            data_index=d_idx,
            noise_index=n_idx,
            return_gpu=False,
            N=N, dt=dt, T=Tobs,
        )
        ll_dev = gb.get_ll(
            params, [dA, dE], [pA, pE],
            start_freq_ind=start_freq_ind,
            data_index=d_idx,
            noise_index=n_idx,
            return_gpu=True,
            N=N, dt=dt, T=Tobs,
        )
        self.assertIsInstance(ll_cpu, np.ndarray)
        self.assertIsInstance(ll_dev, xp.ndarray)
        ll_dev_np = ll_dev.get() if hasattr(ll_dev, "get") else ll_dev
        np.testing.assert_allclose(ll_cpu, ll_dev_np, rtol=1e-14, atol=1e-14)
        self.assertFalse(np.any(np.isnan(ll_cpu)))

        # Verify exact match against manual in-bounds inner product
        A_np = gb.A.get() if hasattr(gb.A, "get") else gb.A
        E_np = gb.E.get() if hasattr(gb.E, "get") else gb.E
        s_np = (gb.start_inds - start_freq_ind).get() if hasattr(gb.start_inds, "get") else (gb.start_inds - start_freq_ind)
        dA_np, dE_np = (dA.get() if hasattr(dA, "get") else dA), (dE.get() if hasattr(dE, "get") else dE)
        pA_np, pE_np = (pA.get() if hasattr(pA, "get") else pA), (pE.get() if hasattr(pE, "get") else pE)
        d_idx_np, n_idx_np = (d_idx.get() if hasattr(d_idx, "get") else d_idx), (n_idx.get() if hasattr(n_idx, "get") else n_idx)
        for b in range(num_bin):
            js = np.arange(N) + int(s_np[b])
            mask = (js >= 0) & (js < data_len)
            j_ok = js[mask]
            dh = 4.0 * gb.df * np.sum(
                np.conj(dA_np[d_idx_np[b], j_ok]) * A_np[b, mask] / pA_np[n_idx_np[b], j_ok]
                + np.conj(dE_np[d_idx_np[b], j_ok]) * E_np[b, mask] / pE_np[n_idx_np[b], j_ok]
            )
            hh = 4.0 * gb.df * np.sum(
                (np.abs(A_np[b, mask]) ** 2) / pA_np[n_idx_np[b], j_ok]
                + (np.abs(E_np[b, mask]) ** 2) / pE_np[n_idx_np[b], j_ok]
            )
            expected_ll = -0.5 * (gb.d_d + hh - 2.0 * dh.real)
            self.assertAlmostEqual(float(ll_cpu[b]), float(expected_ll), places=10)

        # Verify prepare_additional_args raises ValueError rather than returning it
        with self.assertRaises(ValueError):
            gb.prepare_additional_args(1.0)

        # Verify get_N high-frequency band boundaries (0.03..0.1 Hz -> 512*mult, >=0.1 Hz -> 1024*mult)
        from gbgpu.utils.utility import get_N
        n_vals = get_N(np.full(3, 1e-24), np.array([0.02, 0.05, 0.15]), Tobs)
        self.assertGreaterEqual(int(n_vals[1]), 512)
        self.assertGreaterEqual(int(n_vals[2]), 1024)

"""Things that failed, or changed the input, before."""

import inspect
import textwrap
import unittest

import numpy as np

import gbgpu
import gbgpu.cutils
from gbgpu.gbgpu import GBGPU
from gbgpu.thirdbody import third_body_factors
from lisatools.detector import EqualArmlengthOrbits
from lisatools.utils.constants import G_SI, MSUN_SI, YRSID_SI


def small_orbits():
    """Orbits on a grid of an hour and a half, which takes little memory."""
    orbits = EqualArmlengthOrbits(force_backend="cpu")
    orbits.configure(dt=5000.0)
    return orbits


class BackendTest(unittest.TestCase):
    def test_has_backend_takes_the_names_of_get_backend(self):
        self.assertTrue(gbgpu.has_backend("cpu"))
        cuda = any(gbgpu.has_backend(f) for f in ("cuda13x", "cuda12x", "cuda11x"))
        for name in ("cuda", "gpu", "gbgpu_cuda"):
            self.assertEqual(gbgpu.has_backend(name), cuda)

    def test_first_backend_of_a_list_or_of_one_name(self):
        for names in ("cpu", ["cpu"], ["gbgpu_cpu"], ["cuda12x", "cpu"]):
            with self.subTest(names=names):
                self.assertIn(gbgpu.get_first_backend(names).name, ("gbgpu_cpu", "gbgpu_cuda12x"))

    def test_the_loaders_raise_what_the_registry_catches(self):
        from gpubackendtools.gpubackendtools import BackendUnavailableException, MissingDependencies
        self.assertIs(gbgpu.cutils.BackendUnavailableException, BackendUnavailableException)
        self.assertIs(gbgpu.cutils.MissingDependencies, MissingDependencies)

    def test_every_public_name_exists(self):
        for name in gbgpu.__all__:
            self.assertTrue(hasattr(gbgpu, name), name)

    @unittest.skipIf(gbgpu.has_backend("gpu"), "the default is a GPU, and so must the orbits be")
    def test_a_backend_is_found_without_asking(self):
        self.assertEqual(GBGPU(orbits=small_orbits()).backend.name, "gbgpu_cpu")


class MessagesTest(unittest.TestCase):
    """The errors say what to do."""

    def setUp(self):
        self.gb = GBGPU(orbits=small_orbits(), force_backend="cpu")
        self.source = np.array([1e-22, 4e-3, 1.7e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3])

    def test_what_is_missing(self):
        with self.assertRaisesRegex(ValueError, "EqualArmlengthOrbits from lisatools.detector"):
            GBGPU(force_backend="cpu")
        data = np.zeros((2, 100), dtype=complex)
        with self.assertRaisesRegex(ValueError, "inverse_psd"):
            self.gb.get_ll(self.source, data, np.ones((2, 100)))

    def test_years_in_place_of_seconds(self):
        with self.assertRaisesRegex(ValueError, "in seconds"):
            self.gb.run_wave(*self.source, T=1.0, dt=10.0)

    def test_the_table_of_parameters(self):
        self.gb.d_d = 0.0
        data = np.zeros((2, 100), dtype=complex)
        table = np.tile(self.source, (4, 1))
        self.assertEqual(self.gb.get_ll(table, data, np.ones((2, 100)), T=1e6, N=64).shape, (4,))
        with self.assertRaisesRegex(ValueError, r"one row for each binary.*\(9, 4\)"):
            self.gb.get_ll(table.T, data, np.ones((2, 100)), T=1e6, N=64)

    def test_the_example_of_get_ll(self):
        example = inspect.getdoc(GBGPU.get_ll).split(".. code-block:: python\n")[1]
        names = {}
        exec(textwrap.dedent(example), names)
        self.assertEqual(names["ll"].shape, (1000,))
        self.assertLess(names["ll"].max(), 0.0)
        self.assertGreater(names["ll"].max(), -0.1)  # in the middle, close to the binary of the data
        self.assertLess(names["ll"].min(), -100.0)


class InjectionTest(unittest.TestCase):
    def test_the_start_time_counts_against_the_orbits(self):
        orbits = small_orbits()
        T, source = 0.1 * YRSID_SI, (1e-22, 2e-3, 1e-17, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
        gb = GBGPU(orbits=orbits, force_backend="cpu")
        A, _ = gb.inject_signal(*source, fmax=3e-3, T=T, dt=15.0, N=64)
        self.assertTrue(np.any(A != 0.0))
        gb = GBGPU(orbits=orbits, force_backend="cpu", t0=float(orbits.t_base.max()) - 0.5 * T)
        with self.assertRaises(ValueError):
            gb.inject_signal(*source, fmax=3e-3, T=T, dt=15.0, N=64)


class ThirdBodyTest(unittest.TestCase):
    def test_the_factors_give_the_velocity_of_the_orbit(self):
        # Robson et al. 2018 (arXiv:1806.00500): the factors of eq. (13) against the velocity
        # vector of eq. (7), turned by the matrices (8) to (10), on the line of sight (11).
        rng = np.random.default_rng(3)
        n = 50
        M, mc, P2 = rng.uniform(0.5, 1.5, n), rng.uniform(0.01, 1.0, n), rng.uniform(0.5, 10.0, n)
        e2, iota = rng.uniform(0.0, 0.8, n), np.arccos(rng.uniform(-1.0, 1.0, n))
        Omega2, omega2, phi2, lam = rng.uniform(0.0, 2 * np.pi, (4, n))
        beta = np.arcsin(rng.uniform(-1.0, 1.0, n))

        before = [x.copy() for x in (M, mc, P2)]
        A2, varpi, _ = third_body_factors(
            M, mc, P2, e2, iota, Omega2, omega2, phi2, lam, beta, third_mass_unit="MSUN")
        for now, then in zip((M, mc, P2), before):
            np.testing.assert_array_equal(now, then)
        found = A2 * (np.sin(phi2 + varpi) + e2 * np.sin(varpi))

        Gm = G_SI * (M + mc) * MSUN_SI
        a2 = (Gm * (P2 * YRSID_SI / (2 * np.pi)) ** 2) ** (1 / 3)
        v1 = mc / (M + mc) * np.sqrt(Gm / (a2 * (1 - e2**2))) * np.array(
            [-np.sin(phi2), np.cos(phi2) + e2, 0.0 * phi2])

        def turn_z(angle, v):
            c, s = np.cos(angle), np.sin(angle)
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

        v = turn_z(omega2, v1)
        c, s = np.cos(iota), np.sin(iota)
        v = turn_z(Omega2, np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]))
        sight = np.array([np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)])
        np.testing.assert_allclose(found, np.sum(sight * v, axis=0), rtol=1e-9, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

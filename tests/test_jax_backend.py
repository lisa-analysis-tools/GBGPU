"""The backend ``gbgpu_jax``: what it has gives the numbers of the C++ backend, and the rest says so."""
import copy
import dataclasses
import importlib.util
import pathlib
import pickle
import re
import subprocess
import sys
import unittest

import numpy as np

import gbgpu

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
HAVE_JAX = importlib.util.find_spec("jax") is not None


class LightImportTest(unittest.TestCase):
    def test_import_does_not_load_jax(self):
        code = ("import sys, gbgpu, gbgpu.gbcomps, gbgpu.gb_likelihood\n"
                "assert gbgpu.get_backend('cpu').name == 'gbgpu_cpu'\n"
                "assert 'jax' not in sys.modules, 'jax'")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])

    def test_without_jax_the_backend_is_unavailable(self):
        code = ("import sys\nsys.modules['jax'] = None\nimport gbgpu\n"
                "assert not gbgpu.has_backend('jax')\nassert gbgpu.has_backend('cpu')")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])


@unittest.skipUnless(HAVE_JAX, "needs jax")
class TableTest(unittest.TestCase):
    def test_it_loads(self):
        import jax.numpy as jnp

        backend = gbgpu.get_backend("jax")
        self.assertEqual(backend.name, "gbgpu_jax")
        self.assertIs(backend.xp, jnp)
        self.assertEqual(jnp.ones(1).dtype, np.float64)
        self.assertIs(pickle.loads(pickle.dumps(copy.deepcopy(backend))), backend)

    def test_what_is_missing_raises_when_it_is_used(self):
        from gbgpu.cutils import GBGPUBackendMethods

        backend = gbgpu.get_backend("jax")
        lack = set()
        for slot in dataclasses.fields(GBGPUBackendMethods):
            entry = getattr(backend, slot.name)
            if slot.default is None or slot.name in ("xp", "TDITypeDict", "check_orbits"):
                continue
            try:
                entry()
            except NotImplementedError as error:
                self.assertIn(f"{slot.name} is not available in the JAX backend of gbgpu", str(error))
                lack.add(slot.name)
            except TypeError:       # a real class, called without its arguments
                pass
        self.assertTrue({"get_ll", "fill_global", "LISAResponseWrap", "FDDomainWrap"} <= lack, lack)
        self.assertFalse({"GBComputationGroupWrap", "GBTDIonTheFlyWrap", "OrbitsWrap"} & lack, lack)

    def test_the_method_names_are_those_of_cpp(self):
        from gbgpu.jax.wdm.computation_group import NOT_IN_JAX

        for name in ("GBComputationGroupWrap", "GBTDIonTheFlyWrap"):
            cpp, jax = (getattr(gbgpu.get_backend(b), name) for b in ("cpu", "jax"))
            names = {n for n in dir(cpp) if not n.startswith("_") and callable(getattr(cpp, n))}
            names -= {"get_buffer_size", "get_fd_buffer_size"}       # for the work arrays of the C++ code
            self.assertGreater(len(names), 1)
            self.assertEqual(names - set(dir(jax)), set(), name)
        group = gbgpu.get_backend("jax").GBComputationGroupWrap()
        for name in NOT_IN_JAX:
            with self.assertRaisesRegex(NotImplementedError, f"{name} is not available in the JAX backend of gbgpu"):
                getattr(group, name)()
        self.assertNotIn("gb_wdm_het_get_ll", NOT_IN_JAX)

    def test_the_old_import_paths(self):
        from gbgpu.jax.tdi_on_the_fly import gb_run_wave_tdi, run_wave_tdi
        from gbgpu.jax.wdm import (ALPHA_AUTO, fast_wdm_inner_heterodyne_jax, gb_chunk_fd_to_wdm_jax,
                                   gb_wdm_het_fill_global_jax, gb_wdm_het_get_ll_jax, gb_wdm_het_swap_ll_jax)
        from gbgpu.jax.wdm.fast_inner_heterodyne import ALPHA_HET_NARROW, ALPHA_HET_WIDE, ALPHA_TD
        from gbgpu.jax.wdm.heterodyne_kernels import (TDI_AE, TDI_AET, TDI_XYZ, gb_wdm_het_get_ll_grad_jax,
                                                      gb_wdm_het_hessian_jax, gb_wdm_het_swap_ll_grad_jax)
        from gbgpu.jax.wdm.kernels import gb_wdm_get_ll_jax
        from gbgpu.jax.wdm.signal_het_kernels import gb_signal_het_fd_centered_jax
        from lisatools.jax.wdm import chunked_het

        self.assertIs(gb_wdm_het_get_ll_jax, chunked_het.wdm_het_get_ll_jax)
        self.assertEqual((TDI_XYZ, TDI_AET, TDI_AE, ALPHA_AUTO), (1, 2, 3, -1.0))
        self.assertEqual((ALPHA_TD, ALPHA_HET_WIDE, ALPHA_HET_NARROW), (0.02, 0.01, 0.05))
        for function in (gb_run_wave_tdi, run_wave_tdi, fast_wdm_inner_heterodyne_jax, gb_chunk_fd_to_wdm_jax,
                         gb_wdm_het_fill_global_jax, gb_wdm_het_swap_ll_jax, gb_wdm_het_get_ll_grad_jax,
                         gb_wdm_het_hessian_jax, gb_wdm_het_swap_ll_grad_jax, gb_wdm_get_ll_jax,
                         gb_signal_het_fd_centered_jax):
            self.assertTrue(callable(function))


@unittest.skipUnless(HAVE_JAX, "needs jax")
class SameNumbersTest(unittest.TestCase):
    """Every layout of the data and the noise, on the grid of the tests for the noise mirror."""

    @classmethod
    def setUpClass(cls):
        from gbgpu.gbcomps import GBWDMComputations
        from psd_mirror_fixture import build_fixture

        cls.fixture = fx = build_fixture()
        cls.cpp = fx["chunked"]
        cls.jax = GBWDMComputations(*cls.cpp.args, **{**cls.cpp.kwargs, "force_backend": "jax"})
        # noise, so that <d|h> is not <h|h>
        rng, size = np.random.default_rng(5), np.abs(fx["slabs_full"]).max()
        cls.size = size
        cls.noise = {n: 0.1 * size * rng.normal(size=h.linear_data_arr[0].size) for n, h in fx["holders"].items()}

    def holder(self, name):
        holder = copy.copy(self.fixture["holders"][name])
        holder.linear_data_arr = [holder.linear_data_arr[0] + self.noise[name]]
        holder.linear_psd_arr = [holder.linear_psd_arr[0] / self.size ** 2]
        return holder

    def assert_same(self, found, expected, norm):
        self.assertLess((np.abs(np.asarray(found) - expected) / norm).max(), 1e-12)

    def test_inner_products(self):
        fx, where = self.fixture, dict(data_index=self.fixture["di"], noise_index=self.fixture["di"])
        for name in fx["holders"]:
            holder = self.holder(name)
            noise_max = np.abs(holder.linear_psd_arr[0]).max()
            d_d = (holder.linear_data_arr[0].reshape(2, -1) ** 2).sum(axis=1)[fx["di"]] * noise_max
            for half_width in (1, 3):
                with self.subTest(holder=name, half_width=half_width):
                    for comp in (self.cpp, self.jax):
                        comp.get_ll_wdm(fx["params"], holder, m_band_half_width=half_width, **where)
                    h_h = self.cpp.h_h_out
                    self.assertGreater(h_h.min(), 0.0)
                    self.assert_same(self.jax.h_h_out, h_h, h_h)
                    self.assert_same(self.jax.d_h_out, self.cpp.d_h_out, np.sqrt(d_d * h_h))
                    self.assert_same(self.jax.d_h_im_out, self.cpp.d_h_im_out, np.sqrt(d_d * h_h))

                    cpp, jax = (c.get_swap_ll_wdm(fx["params"], fx["params_remove"], holder,
                                                  m_band_half_width=half_width, **where)[2:]
                                for c in (self.cpp, self.jax))
                    a, r = np.sqrt(cpp[2]), np.sqrt(cpp[3])
                    for x, y, norm in zip(jax, cpp, (np.sqrt(d_d) * a, np.sqrt(d_d) * r, a * a, r * r, a * r)):
                        self.assert_same(x, y, norm)
                    self.assert_same(self.jax.add_remove_im_out, self.cpp.add_remove_im_out, a * r)

    def test_the_gradient_of_the_engine(self):
        """Through the engine that the moves of the fit talk to, against differences of the C++ result."""
        from gbgpu.gb_likelihood import WDMBandLikelihoodEngine

        fx, holder = self.fixture, self.holder("full_perslot")
        rows = slice(2, 4)               # not the sources that are in the data: there the gradient is small
        params, where = fx["params"][rows], dict(data_index=fx["di"][rows], noise_index=fx["di"][rows])
        engine = WDMBandLikelihoodEngine(gb_comps=self.jax, basis_settings=fx["wdm_set"], nchannels=3,
                                         tdi_channel_setup="XYZ")
        gradient = np.asarray(engine.get_ll_grad(holder, params, N_vals=None, **where))
        second = np.asarray(engine.hessian(holder, params, N_vals=None, **where))
        step = 0.003 / np.sqrt(np.abs(np.einsum("bii->bi", second)))
        size = np.abs(gradient * step).max()
        for i in range(9):
            def moved(k):
                p = params.copy()
                p[:, i] += k * step[:, i]
                return np.array(self.cpp.get_ll_wdm(p, holder, **where))
            by_hand = (8 * (moved(1) - moved(-1)) - moved(2) + moved(-2)) / 12
            np.testing.assert_allclose(gradient[:, i] * step[:, i], by_hand, rtol=0, atol=1e-6 * size,
                                       err_msg=f"parameter {i}")
        metric = np.asarray(engine.hessian(holder, params, N_vals=None, psd_fix=True, chunk=1, **where))
        self.assertGreater(np.linalg.eigvalsh(metric * step[:, :, None] * step[:, None]).min(), 0.0)

    def test_it_can_be_pickled(self):
        fx, holder = self.fixture, self.holder("full_perslot")
        before = self.jax.get_ll_wdm(fx["params"], holder).copy()
        for again in (pickle.loads(pickle.dumps(self.jax)), copy.deepcopy(self.jax)):
            self.assertEqual(again.backend.name, "gbgpu_jax")
            np.testing.assert_array_equal(again.get_ll_wdm(fx["params"], holder), before)

    def test_the_signal_on_the_fly(self):
        from lisatools.response.tdionfly import GBTDIonTheFly

        t = self.cpp.t_ref + np.linspace(1e4, 1.2e6, 50)
        params = self.fixture["params"][:3]
        cpp, jax = (GBTDIonTheFly(t, 1.3e6, self.cpp.t_ref, 1.0, 3, orbits=self.cpp.orbits,
                                  tdi_config="2nd generation", force_backend=b)(*params.T, return_spline=False)
                    for b in ("cpu", "jax"))
        a, b = (np.asarray(x.tdi_amp) * np.exp(-1j * (np.asarray(x.tdi_phase) + np.asarray(x.phase_ref)[:, None]))
                for x in (cpp, jax))
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-8 * np.abs(a).max())


@unittest.skipUnless(HAVE_JAX, "needs jax")
class DocumentationTest(unittest.TestCase):
    def test_the_example(self):
        """It runs, and does what its comments say."""
        page = (ROOT / "docs" / "source" / "user" / "jax.rst").read_text(encoding="utf-8")
        block = re.search(r"code-block:: python\n\n((?:    .*\n|\n)+)", page).group(1)
        names = {}
        exec("\n".join(line[4:] for line in block.splitlines()), names)
        self.assertGreater(names["snr"], 10.0)
        sigma = np.sqrt(np.diag(names["covariance"]))
        start = names["here"][0, names["measured"]]
        injected = names["injected"][0, names["measured"]]
        self.assertGreater(abs(start - injected)[0] / injected[0], 9e-4)
        self.assertLess(np.abs((names["better"] - injected) / sigma).max(), 0.01)


if __name__ == "__main__":
    unittest.main()

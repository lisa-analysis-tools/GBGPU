"""A lookup computation gives its orbit tables back when it is no longer used."""

import gc
import unittest
import weakref
from unittest import mock

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import WDMSettings

from gbgpu import gblookupcomputations


class Scorer:
    """Stands in for ``GBLookupComputations``, which needs a lookup table."""

    def __init__(self, chunked, table, **kwargs):
        self.chunked = chunked


class FreedTest(unittest.TestCase):
    def test_it_is_freed_without_the_garbage_collector(self):
        orbits = EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=86400.0)
        orbits.pycppdetector_args  # builds the coarse grid now
        with mock.patch.object(gblookupcomputations, "GBLookupComputations", Scorer):
            comp = gblookupcomputations.GBLookupWDMComputations(
                WDMSettings(Nf=32, Nt=64, dt=15.0, force_backend="cpu"),
                t_ref=0.0, Nt_sub=16, n_pad=2, N_sparse=64, orbits=orbits,
                tdi_config="1st generation", force_backend="cpu", lookup_table=None)
        self.assertEqual(comp._lookup.chunked.t_ref, comp.t_ref)  # it still reaches its owner
        ref = weakref.ref(comp)
        gc.disable()
        try:
            del comp
            self.assertIsNone(ref())
        finally:
            gc.enable()


if __name__ == "__main__":
    unittest.main()

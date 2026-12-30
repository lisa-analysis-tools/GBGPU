"""Check an installed CPU wheel of gbgpu.

Imports the package, loads the CPU backend, makes the waveform of one galactic binary, and
compares two likelihoods with a direct sum: the older one in the frequency domain, and the
heterodyned one in the wavelet domain. Run it with the Python that has the wheel installed:

    python tools/smoke_cpu.py
"""

import gpubackendtools
import lisatools
import numpy as np
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import WDMSettings

import gbgpu
from gbgpu.gbcomps import GBWDMComputations
from gbgpu.gbgpu import GBGPU

DAY = 86400.0
# amplitude, f0, fdot, fddot, phi0, inclination, polarisation, longitude, latitude
BINARY = np.array([1e-22, 3.03e-3, 1e-17, 0.0, 0.1, 0.4, 0.3, 1.2, 0.5])


class Holder:
    """Data and inverse noise covariance, in the form that the computations read."""

    def __init__(self, data, inverse_noise):
        self.linear_data_arr = [np.ascontiguousarray(data).ravel()]
        self.linear_psd_arr = [np.ascontiguousarray(inverse_noise).ravel()]

    def __len__(self):
        return 1


def make_orbits():
    # The default grid takes 2 GB. This one is coarser and exact enough here.
    return EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")


def check_frequency_domain(orbits):
    """The older kernels (GBGPU_WITH_SHAREDMEM), which get_ll needs."""
    gb = GBGPU(orbits=orbits, force_backend="cpu")
    gb.d_d = 0.0
    settings = dict(N=256, dt=15.0, T=180 * DAY)
    gb.run_wave(*BINARY[:, None], **settings)
    print(f"waveform: |A| up to {np.abs(gb.A).max():.2e} at a strain of {BINARY[0]:.0e}")
    assert np.isfinite(gb.A).all() and np.abs(gb.A).max() > 0

    data = np.asarray(gb.inject_signal(*BINARY, **settings))
    noise = np.ones(data.shape)
    ll = gb.get_ll(BINARY[None, :], data, noise, **settings)
    expected = 0.5 * 4.0 / settings["T"] * np.sum(np.abs(data) ** 2)
    print(f"likelihood / direct sum, frequency domain: 1 + {ll[0] / expected - 1:.1e}")
    np.testing.assert_allclose(ll, expected, rtol=1e-6)


def check_wavelet_domain(orbits):
    Nf, Nt, dt = 180, 720, 20.0
    wdm = WDMSettings(
        Nf, Nt, dt, min_freq=1e-3, max_freq=6e-3,
        min_time=60 * Nf * dt, max_time=(Nt - 60) * Nf * dt, force_backend="cpu",
    )  # fmt: skip
    computations = GBWDMComputations(
        wdm, t_ref=0.0, Nt_sub=256, n_pad=32, N_sparse=256, N_cp_sig=48, N_cp_orbit=32,
        orbits=orbits, tdi_config="2nd generation", tdi_type="XYZ", d_d=0.0, force_backend="cpu",
    )  # fmt: skip

    def template(parameters):
        out = np.zeros((3, int(wdm.Nf_active), int(wdm.Nt_active)))
        computations.fill_global_wdm(
            parameters[None, :], out.reshape(-1), data_index=np.zeros(1, np.int32), factors=np.ones(1)
        )
        return out

    # Data that differ from the template, and channels with correlated noise
    other = BINARY.copy()
    other[0] *= 1.3
    other[4] += 0.7
    data, h = template(other), template(BINARY)
    covariance = np.array([[1.0, -0.3, -0.3], [-0.3, 1.1, -0.3], [-0.3, -0.3, 0.9]])
    inverse = np.linalg.inv(covariance)
    noise = np.broadcast_to(inverse[:, :, None, None], (3, 3, *h.shape[1:]))
    index = np.zeros(1, np.int32)
    computations.get_ll_wdm(
        BINARY[None, :], Holder(data, noise), data_index=index, noise_index=index
    )
    for name, result, left in (
        ("<d|h>", computations.d_h_out, data),
        ("<h|h>", computations.h_h_out, h),
    ):
        expected = np.einsum("ab,amn,bmn->", inverse, left, h)
        print(f"{name} / direct sum, wavelet domain: 1 + {result[0] / expected - 1:.1e}")
        np.testing.assert_allclose(result[0], expected, rtol=1e-6)


def main():
    print(f"gbgpu {gbgpu.__version__} in {gbgpu.__file__}")
    print(f"lisatools {lisatools.__version__}, gpubackendtools {gpubackendtools.__version__}")
    assert not gbgpu._is_editable, "this is the source tree, not an installed wheel"
    assert gbgpu.get_backend("cpu").xp is np

    orbits = make_orbits()
    check_frequency_domain(orbits)
    check_wavelet_domain(orbits)
    print("CPU wheel ok")


if __name__ == "__main__":
    main()

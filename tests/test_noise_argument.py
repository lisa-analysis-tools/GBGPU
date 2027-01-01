"""The noise of the frequency-domain likelihoods: a noise matrix of lisatools, or an array with the inverse."""

import warnings

import numpy as np
import pytest

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings, WDMSettings
from lisatools.sensitivity import (
    AE1SensitivityMatrix,
    AET1SensitivityMatrix,
    XYZ1SensitivityMatrix,
    get_sensitivity,
)

from gbgpu.gbgpu import GBGPU

T, DT = 3.0e6, 10.0
BINARY = np.array([1e-22, 4e-3, 1.7e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3])
SIZE = 15001  # frequencies from 0 to 5 mHz
MATRIX = {"AE": AE1SensitivityMatrix, "AET": AET1SensitivityMatrix, "XYZ": XYZ1SensitivityMatrix}


@pytest.fixture(scope="module")
def gb():
    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    made = GBGPU(orbits=orbits, force_backend="cpu")
    made.d_d = 0.0
    return made


def grid(**kwargs):
    return FDSettings(N=SIZE, df=1 / T, force_backend="cpu", **kwargs)


def data_of(gb, channels):
    """One binary as data, in the channels asked for."""
    full = np.zeros((3, SIZE), dtype=complex)
    gb.run_wave(*BINARY[:, None], T=T, dt=DT, N=256)
    first = int(gb.start_inds[0])
    full[:, first : first + 256] = (gb.XYZf if channels == "XYZ" else gb.AETf)[0]
    return full[: len(channels)]


def others():
    many = np.tile(BINARY, (4, 1))
    many[:, 1] += np.array([0.0, 0.3, -0.7, 2.0]) / T
    many[:, 0] *= np.array([1.0, 0.8, 1.3, 1.0])
    return many


@pytest.mark.parametrize("channels", ["AE", "AET", "XYZ"])
def test_matrix_and_array_give_the_same(gb, channels):
    """Every method takes the noise matrix, and it means the same as its inverse as an array."""
    data, noise, many = data_of(gb, channels), MATRIX[channels](grid()), others()
    inverse = np.array(noise.invC)
    assert np.all(np.isfinite(inverse)) and inverse[..., -1].max() > 1e30
    kwargs = dict(T=T, dt=DT, tdi_channel_setup=channels)

    like = gb.get_ll(many, data, noise, **kwargs)
    np.testing.assert_array_equal(like, gb.get_ll(many, data, inverse, **kwargs))
    assert like[0] == like.max() and like[0] > 10.0  # <h|h> / 2, as <d|d> is left out

    fstat = gb.get_fstat_ll(many[:, [1, 2, 3, 7, 8]], data, noise, **kwargs)
    np.testing.assert_array_equal(fstat, gb.get_fstat_ll(many[:, [1, 2, 3, 7, 8]], data, inverse, **kwargs))
    np.testing.assert_allclose(fstat[0], 2 * like[0], rtol=1e-6)  # the best amplitudes are those of the data

    swap = gb.swap_likelihood_difference(many, many[::-1], data, noise, **kwargs)
    np.testing.assert_array_equal(swap, gb.swap_likelihood_difference(many, many[::-1], data, inverse, **kwargs))

    kwargs.update(inds=np.array([0, 1, 4]))
    information = gb.information_matrix(many, noise, **kwargs)
    np.testing.assert_array_equal(information, gb.information_matrix(many, inverse, **kwargs))
    np.testing.assert_allclose(information[0, 0, 0] * BINARY[0] ** 2, 2 * like[0], rtol=1e-6)


def test_matrix_has_its_own_frequencies(gb):
    """The matrix may start elsewhere than the data. An array starts where the data start."""
    data, many = data_of(gb, "AE"), others()
    whole, upper = AE1SensitivityMatrix(grid()), AE1SensitivityMatrix(grid(min_freq=2e-3, max_freq=4.5e-3))
    assert upper.basis_settings.ind_min == 6000
    expected = gb.get_ll(many, data, whole, T=T, dt=DT)
    np.testing.assert_allclose(gb.get_ll(many, data, upper, T=T, dt=DT), expected, rtol=1e-12)
    cut = dict(start_freq_ind=9000, T=T, dt=DT)
    np.testing.assert_allclose(gb.get_ll(many, data[:, 9000:], upper, **cut), expected, rtol=1e-12)
    np.testing.assert_allclose(gb.get_ll(many, data[:, 9000:], whole.invC[:, 9000:], **cut), expected, rtol=1e-12)
    np.testing.assert_allclose(
        gb.information_matrix(many, upper, T=T, dt=DT), gb.information_matrix(many, whole, T=T, dt=DT), rtol=1e-12
    )


def test_density_in_place_of_its_inverse(gb):
    """The density itself made every product zero, without a word."""
    data = data_of(gb, "AE")
    density = get_sensitivity(np.arange(1, SIZE + 1) / T, sens_fn="A1TDISens") * np.ones((2, 1))
    density[:, 0] = np.inf  # as at the frequency 0
    with pytest.raises(ValueError, match="not its inverse"):
        gb.get_ll(others(), data, density, T=T, dt=DT)
    with pytest.raises(ValueError, match="not its inverse"):
        gb.information_matrix(others(), density, T=T, dt=DT)
    gb.get_ll(others(), data, 1 / density, T=T, dt=DT)
    gb.get_ll(others(), data, np.ones((2, SIZE)), T=T, dt=DT)  # whitened data
    assert np.all(gb.get_ll(others(), data, np.zeros((2, SIZE)), T=T, dt=DT) == 0.0)


def test_matrix_that_does_not_fit(gb):
    """Errors say what does not fit."""
    data, many = data_of(gb, "AE"), others()
    with pytest.raises(ValueError, match="frequency spacing"):
        gb.get_ll(many, data, AE1SensitivityMatrix(FDSettings(N=SIZE, df=2 / T, force_backend="cpu")), T=T, dt=DT)
    with pytest.raises(ValueError, match="WDMSettings"):
        wavelets = WDMSettings(64, 64, DT, force_backend="cpu", min_freq=2e-3)
        gb.get_ll(many, data, AE1SensitivityMatrix(wavelets), T=T, dt=DT)
    with pytest.raises(ValueError, match="AE1SensitivityMatrix"):
        gb.get_ll(many, data, XYZ1SensitivityMatrix(grid()), T=T, dt=DT)
    with pytest.raises(ValueError, match="XYZ2SensitivityMatrix"):
        gb.get_ll(many, data_of(gb, "XYZ"), AET1SensitivityMatrix(grid()), T=T, dt=DT, tdi_channel_setup="XYZ")


def test_old_name(gb):
    """``psd=`` still works and warns; both names together are an error."""
    data, inverse = data_of(gb, "AE"), np.array(AE1SensitivityMatrix(grid()).invC)
    with pytest.warns(DeprecationWarning, match="inverse_psd"):
        old = gb.get_ll(others(), data, psd=inverse, T=T, dt=DT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new = gb.get_ll(others(), data, inverse_psd=inverse, T=T, dt=DT)
    np.testing.assert_array_equal(old, new)
    with pytest.raises(TypeError, match="same argument"), pytest.warns(DeprecationWarning):
        gb.get_ll(others(), data, psd=inverse, inverse_psd=inverse, T=T, dt=DT)

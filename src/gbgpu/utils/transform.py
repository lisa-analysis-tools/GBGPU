"""The Fourier transform of a slowly changing signal on a carrier, from few samples.

A galactic binary is a carrier times a slow function ``s(t)``. The slow function needs tens to hundreds
of samples where the signal has millions. A plain FFT of these samples has an error of its own: the
observation starts and stops abruptly, and the jump between the two ends, ``s(T) - s(0)``, has a
spectrum that falls only as one over the frequency. A jump in the slope falls as its square.

The transforms of a ramp with the same jump, and of a parabola with the same jump in the slope, are
known in closed form, for any number of samples. So both are taken out of the FFT of the few samples,
and put back as the full number of samples has them. What is left of ``s`` has equal ends, and its FFT
converges fast. The closed forms hold at every frequency, and give the values further away than the
FFT reaches.
"""

import numpy as np

from lisatools.utils.utility import get_array_module

#: Distance of the samples that give the slope at the two ends, in steps between the others.
END_STEP = 0.125


def sample_positions(M, xp=np):
    """Where :func:`transform_on_carrier` needs the slow function, from 0 (start) to 1 (end).

    In rising order: ``M`` equal steps with both ends, and two more samples close to each end for the slope.
    """
    near = END_STEP / M
    ends = xp.asarray([0.0, near, 2 * near]), xp.asarray([1 - 2 * near, 1 - near, 1.0])
    return xp.concatenate([ends[0], xp.arange(1, M) / M, ends[1]])


def ramp_transform(bins, num_samples, T):
    """Transform of the ramp ``t / T`` with ``num_samples`` samples over the time ``T``.

    This is ``(T / M) sum_n (n / M) exp(-2 pi i k n / M)`` with ``M = num_samples``, in closed form.

    Args:
        bins (xp.ndarray): The integers ``k``: frequencies in units of ``1 / T``.
        num_samples (int): Number of samples ``M``.
        T (float): Duration [s].

    Returns:
        xp.ndarray: Complex values [s], shape of ``bins``.
    """
    xp = get_array_module(bins)
    full_turn = bins % num_samples == 0
    angle = xp.where(full_turn, 1.0, np.pi * bins / num_samples)
    out = (T / num_samples) * (-0.5 + 0.5j / xp.tan(angle))
    return xp.where(full_turn, T * (num_samples - 1) / (2.0 * num_samples), out)


def parabola_transform(bins, num_samples, T):
    """Transform of the parabola ``(x^2 - x) / 2``, ``x = t / T``: equal ends, and a jump of 1 in its slope.

    Arguments and result as for :func:`ramp_transform`.
    """
    xp = get_array_module(bins)
    full_turn = bins % num_samples == 0
    angle = xp.where(full_turn, 1.0, np.pi * bins / num_samples)
    out = T / (4.0 * num_samples**2 * xp.sin(angle) ** 2)
    return xp.where(full_turn, -T * (1.0 - 1.0 / num_samples**2) / 12.0, out)


def transform_on_carrier(slow, num_samples, T, N):
    """Transform of ``s(t) exp(2 pi i q t / T)`` on ``N`` bins around ``q``.

    For the real signal that is twice the real part of this, the result is ``dt * rfft`` of its
    ``num_samples`` samples, without the wing of its mirror image at ``-q``. It is smaller than the
    wing at ``q`` by a factor of about ``2q``, and without it a change of the phase is one factor for all bins.

    Args:
        slow (xp.ndarray): ``s`` at the times ``T * sample_positions(M)``,
            ``(..., M + 5)``. ``M`` must be even, and large enough for
            ``s`` without its jumps.
        num_samples (int): Number of samples of the signal, ``T / dt``.
        T (float): Duration [s].
        N (int): Number of bins, from ``q - N // 2`` on. It may be larger or smaller than ``M``.

    Returns:
        xp.ndarray: Complex values, ``(..., N)``.
    """
    xp = get_array_module(slow)
    M = slow.shape[-1] - 5
    regular = xp.concatenate([slow[..., :1], slow[..., 3 : M + 2]], axis=-1)
    jump = (slow[..., -1] - slow[..., 0])[..., None]
    # the slopes by one-sided differences of second order, per unit of t / T
    at_start = -3.0 * slow[..., 0] + 4.0 * slow[..., 1] - slow[..., 2]
    at_end = 3.0 * slow[..., -1] - 4.0 * slow[..., -2] + slow[..., -3]
    slope = ((at_end - at_start) * M / (2.0 * END_STEP))[..., None]

    # the ends, at every frequency
    bins = xp.arange(N) - N // 2
    out = jump * ramp_transform(bins, num_samples, T) + slope * parabola_transform(bins, num_samples, T)

    # the rest of s, where the FFT of the M samples has values
    lo, hi = max(0, N // 2 - M // 2), min(N, N // 2 + M // 2)
    fft = xp.fft.fftshift(xp.fft.fft(regular, axis=-1), axes=-1) * (T / M)
    shift = M // 2 - N // 2
    near = bins[lo:hi]
    out[..., lo:hi] += fft[..., lo + shift : hi + shift]
    out[..., lo:hi] -= jump * ramp_transform(near, M, T) + slope * parabola_transform(near, M, T)
    return out


def window_values(x, window=None, alpha=0.0):
    """A window at the positions ``x``, from 0 at the first sample to 1 at the last.

    Args:
        x (xp.ndarray): Positions.
        window (str, optional): ``"tukey"`` (as ``scipy.signal.windows.tukey``), ``"planck"``, or
            ``None`` for no window.
        alpha (float, optional): Fraction of the time in the two tapers together (``"tukey"``), or in
            each of them (``"planck"``).

    Returns:
        xp.ndarray: Values from 0 to 1, shape of ``x``.

    Raises:
        KeyError: For another name of a window.
    """
    if window not in (None, "tukey", "planck"):
        raise KeyError(
            f"The window '{window}' is not supported. Use 'tukey', 'planck' or None."
        )
    xp = get_array_module(x)
    edge = xp.clip(xp.minimum(x, 1.0 - x), 0.0, None)  # distance to the nearer end
    if window is None or alpha <= 0.0:
        return xp.ones_like(edge)
    if window == "tukey":
        return 0.5 * (1.0 - xp.cos(np.pi * xp.clip(2.0 * edge / alpha, 0.0, 1.0)))
    inside = xp.clip(edge, 1e-12, alpha * (1.0 - 1e-12))
    z = xp.clip(alpha / inside + alpha / (inside - alpha), -700.0, 700.0)
    return xp.where(edge >= alpha, 1.0, 1.0 / (1.0 + xp.exp(z)))

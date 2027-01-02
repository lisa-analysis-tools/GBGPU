Galactic binaries in JAX
~~~~~~~~~~~~~~~~~~~~~~~~

With ``force_backend="jax"`` the likelihood of galactic binaries in the wavelet domain runs in
`JAX <https://docs.jax.dev>`_. It gives the same numbers as the C++ code, and it has two things that the
C++ code does not have: the gradient of the log-likelihood by the nine parameters, and the matrix of
second derivatives. Both come from automatic differentiation, so there are no steps to choose.

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - In JAX
     - Method of :class:`~gbgpu.gbcomps.GBWDMComputations`
   * - Log-likelihood, and the inner products of it
     - ``get_ll_wdm``
   * - The same for one source to add and one to remove
     - ``get_swap_ll_wdm``, ``information_matrix``
   * - Templates
     - ``fill_global_wdm``
   * - Gradient
     - ``get_ll_grad_wdm``, ``get_swap_ll_grad_wdm``
   * - Second derivatives
     - ``hessian_wdm``
   * - The signal on the fly
     - ``lisatools.response.tdionfly.GBTDIonTheFly``

Everything else raises ``NotImplementedError`` when you use it: the F-statistic, the signal
heterodyne, the table of wavelet coefficients, and the frequency domain. The global fit does not use JAX
for galactic binaries.

JAX is an optional package (``pip install jax``). ``import gbgpu`` does not load it. lisatools turns on its
64-bit numbers when the backend is first used; see the page on JAX in the documentation of lisatools if
you use JAX yourself in the same program.

An example
----------

Ten days of data with one binary and no noise, and the derivatives a little away from it:

.. code-block:: python

    import numpy as np
    from lisatools.analysiscontainer import AnalysisContainer
    from lisatools.detector import ESAOrbits
    from lisatools.domains import WDMSettings, WDMSignal
    from lisatools.sensitivity import XYZ2SensitivityMatrix
    from gbgpu.gbcomps import GBWDMComputations

    # the wavelet grid: 128 layers in frequency, 768 pixels in time, every 10 s a sample
    Nf, Nt, dt, start = 128, 768, 10.0, 1.6e7
    orbits = ESAOrbits(force_backend="cpu", linear_interp_setup=False, dt=3600.0)
    grid = WDMSettings(Nf, Nt, dt, t0=start, min_freq=1e-3, max_freq=2e-2, force_backend="cpu")
    binaries = GBWDMComputations(
        grid, t_ref=start, Nt_sub=128, n_pad=16, N_sparse=128, orbits=orbits,
        tdi_config="2nd generation", force_backend="jax")

    # amplitude, f0, fdot, fddot, phi0, inclination, psi, and the sky position
    injected = np.array([[2e-22, 6e-3, 1e-16, 0.0, 1.4, 1.0, 0.7, 2.1, 0.5]])
    data = np.zeros((3, grid.Nf_active, grid.Nt_active))
    binaries.fill_global_wdm(injected, data)
    analysis = AnalysisContainer(WDMSignal(data, grid), XYZ2SensitivityMatrix(grid))

    # <d|h> - <h|h> / 2
    log_like = binaries.get_ll_wdm(injected, analysis)
    snr = np.sqrt(2 * log_like[0])

    # the second derivatives give the error bars, for the parameters other than fdot and fddot,
    # which ten days of data do not measure
    here = injected.copy()
    here[0, 0] *= 1.001
    measured = [0, 1, 4, 5, 6, 7, 8]
    gradient = np.asarray(binaries.get_ll_grad_wdm(here, analysis))[0]
    second = np.asarray(binaries.hessian_wdm(here, analysis))[0]
    covariance = np.linalg.inv(-second[np.ix_(measured, measured)])

    # one step of Newton's method goes back to the injected binary
    better = here[0, measured] + covariance @ gradient[measured]

Speed
-----

JAX compiles a function when it is first called, which takes a few seconds for the gradient. The result
is kept for all objects with the same grid, source and TDI configuration. Sources are computed in
batches of 1, 2, 4, 8, ... rows, so a new number of sources does not always need a new function.

The pieces
----------

The likelihood functions take the source as an argument, and are in lisatools, in
``lisatools.jax.wdm.chunked_het``. Here are the source, and the classes that give the functions the
interface of the C++ ones. If you write JAX code yourself, use the functions: they are pure, so
``jax.jit`` and ``jax.grad`` work on them.

.. automodule:: gbgpu.jax

Backend: ``gbgpu.jax.backend``
------------------------------

.. automodule:: gbgpu.jax.backend
    :members:
    :show-inheritance:

.. automodule:: gbgpu.jax.wdm.computation_group

.. autoclass:: gbgpu.jax.wdm.computation_group.GBComputationGroupWrapJAX
    :show-inheritance:

.. automodule:: gbgpu.jax.wrappers

.. autoclass:: gbgpu.jax.wrappers.GBTDIonTheFlyWrapJAX
    :show-inheritance:

UCB source: ``gbgpu.jax.sources.ucb``
-------------------------------------

.. automodule:: gbgpu.jax.sources.ucb

.. autoclass:: gbgpu.jax.sources.ucb.JaxUCBSource
    :members:
    :show-inheritance:

TDI on the fly: ``gbgpu.jax.tdi_on_the_fly``
--------------------------------------------

.. automodule:: gbgpu.jax.tdi_on_the_fly

.. autofunction:: gbgpu.jax.tdi_on_the_fly.gb_run_wave_tdi

Chunked-heterodyne functions: ``gbgpu.jax.wdm.heterodyne_kernels``
------------------------------------------------------------------

.. automodule:: gbgpu.jax.wdm.heterodyne_kernels

.. automodule:: gbgpu.jax.wdm.fast_inner_heterodyne

Direct WDM kernels: ``gbgpu.jax.wdm.kernels``
---------------------------------------------

.. automodule:: gbgpu.jax.wdm.kernels

.. autofunction:: gbgpu.jax.wdm.kernels.gb_wdm_get_ll_jax

.. autofunction:: gbgpu.jax.wdm.kernels.gb_wdm_fill_global_jax

.. autofunction:: gbgpu.jax.wdm.kernels.gb_wdm_swap_ll_jax

Signal-heterodyne kernels: ``gbgpu.jax.wdm.signal_het_kernels``
---------------------------------------------------------------

.. automodule:: gbgpu.jax.wdm.signal_het_kernels

.. autofunction:: gbgpu.jax.wdm.signal_het_kernels.gb_signal_het_get_ll_sparse_jax

.. autofunction:: gbgpu.jax.wdm.signal_het_kernels.gb_signal_het_fd_centered_jax

.. autofunction:: gbgpu.jax.wdm.signal_het_kernels.gb_signal_het_get_ll_in_kernel_jax

Open TODOs
==========

Things in GBGPU that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 2 January 2027.

Physics and accuracy
--------------------

**Does the signal heterodyne need more nodes for loud sources?**
The number of nodes depends on the length of the observation only
(``GBSignalHetComputations._resolve_v3_nodes`` in ``gbsignalhetcomputations.py``). The error of the
log-likelihood grows with the square of the SNR, and the sweep that gave the numbers had one SNR.
*To settle it:* repeat the sweep for several SNRs, then add the SNR to the table if it matters.
*Open since August 2026.*

**The taper of the frequency-domain kernels.**
With ``tukey_alpha`` the taper of ``GBFDComputations`` follows the ``N_sparse`` samples of the kernel, not those
of the data (``gbfd_build_one_source`` in ``cutils/gb_tdi_on_the_fly.cu``). That is an error of about 2e-5 of the
power with 1024 points. ``get_ll_grad_fd`` leaves out ``tukey_alpha`` and ``edge_frac`` altogether, so with one of
them it is not the gradient of ``get_ll_fd``.
*To settle it:* use ``i / N`` in place of ``i / (N - 1)``, as ``coen-rondeel`` found for the kernels before these
(``l2d-dev``, 0e14ced), and pass both numbers to the gradient.
*Open since December 2026.*

GPU
---

**Routines without a GPU version.**
On a GPU these raise an error that says so: ``gb_fd_swap_ll`` and ``gb_fd_get_ll_grad``, of the
frequency-domain computations, and five of the oldest signal-heterodyne routines
(``gb_signal_het_get_ll``, ``..._get_ll_sparse``, ``..._fill_global_sparse``, ``..._fill_global_in_kernel``,
``..._get_ll_grad_in_kernel``; all in ``cutils/gb_tdi_on_the_fly.cu``). The newer ones, which the global fit
uses, have one.
*To settle it:* decide whether a fit in the frequency domain on a GPU is supported. If it is, the swap
comes first. *Open since June 2026.*

Gradients and JAX
-----------------

**What has no JAX version.**
With ``force_backend="jax"`` the chunked heterodyne in the wavelet domain works, and the signal on the fly. The
F-statistic, the signal heterodyne, the lookup table and the frequency domain raise an error
(``NOT_IN_JAX`` in ``jax/wdm/computation_group.py``). ``jax/wdm/signal_het_kernels.py`` has signal-heterodyne functions
that belong to an older version of the C++ ones; nothing connects them.
*To settle it:* decide which of them a gradient move needs. *Open since January 2027.*

**The JAX backend on a GPU has not been tried.**
The tests run on a CPU. Data in CuPy arrays go to JAX without a copy
(``as_jax`` in ``lisatools.jax.wdm.computation_group``), and results come back through the host.
*To settle it:* run ``tests/test_jax_backend.py`` on a GPU, and time it against the C++ kernels.
*Open since January 2027.*

Build and tests
---------------

**Is the output directory for editable installs needed?**
``cutils/CMakeLists.txt`` puts the compiled modules in another place for an editable install. This came
with the template of the build.
*To settle it:* leave it out and try an editable install. lisatools has the same question.
*Open since 2025.*

**Two old tests check little.**
``tests/test_gbgpu.py`` and ``tests/test_thirdbody.py`` look for numbers that are not ``nan``, mostly.
*To settle it:* compare with recorded values. *Open since December 2026.*

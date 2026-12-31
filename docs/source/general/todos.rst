Open TODOs
==========

Things in GBGPU that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Physics and accuracy
--------------------

**The amplitude does not evolve with the frequency.**
The waveform changes its phase with ``fdot`` and ``fddot``, and keeps one amplitude for the whole
observation (``_construct_slow_part`` in ``gbgpu.py``, and the kernels in ``SharedMemoryGBGPU.cu``).
*To settle it:* estimate the change, 2/3 of the relative change of the frequency, for the binaries that
chirp fastest, and compare it with the statistical error. *Open since December 2022.*

**Steps of a derivative that leave the frequency band.**
``GBGPU.information_matrix`` steps every parameter by up to two times ``eps``. Nothing checks that the
stepped waveform is still inside the noise curve that was given (``gbgpu.py``).
*To settle it:* raise an error, or take a one-sided difference at the edge. *Open since April 2026.*

**Does the signal heterodyne need more nodes for loud sources?**
The number of nodes depends on the length of the observation only
(``GBSignalHetComputations._resolve_v3_nodes`` in ``gbsignalhetcomputations.py``). The error of the
log-likelihood grows with the square of the SNR, and the sweep that gave the numbers had one SNR.
*To settle it:* repeat the sweep for several SNRs, then add the SNR to the table if it matters.
*Open since August 2026.*

**What did "TODO: G" mean?**
This comment stood above four calls of ``get_N`` in ``gbgpu.py``, already without its end in October 2022.
It is gone from the code.
*To settle it:* the maintainer remembers, or the entry goes. *Open since October 2022.*

The older frequency-domain kernels
----------------------------------

**One start frequency for all GPUs.**
``get_ll``, ``get_fstat_ll``, ``generate_global_template`` and ``swap_likelihood_difference`` split their work
over several GPUs, and each GPU can hold another number of data sets. An array ``start_freq_ind`` goes to
all of them unchanged, so it works only if every GPU holds as many data sets as the array has entries
(``gbgpu.py``).
*To settle it:* split the array like the data, or refuse it with several GPUs. *Open since May 2025.*

**Copies of the data in memory.**
The same methods flatten the data and the noise, which copies them at every call, and
``get_fstat_ll`` uses complex arrays for two results that are real (``gbgpu.py``).
*To settle it:* measure the memory with data of the size of a global fit. *Open since May 2025.*

**Kernels that nothing calls.**
``SharedMemoryChiSquaredComp_wrap`` has no caller in Python since ``get_chi_sqared``, which never worked,
is gone.
*To settle it:* remove it when the submission clustering of the other development line no longer uses
these kernels. *Open since December 2026.*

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

**The Hessian is not connected.**
``WDMBandLikelihoodEngine.hessian`` and ``GBSignalHetComputations.hessian_wdm`` pass a call on to a method
that no class has, so they raise. A Hessian from automatic differentiation exists under ``gbgpu/jax/``. The
slots stay for the gradient move that is planned.
*To settle it:* connect the two, and test the Hessian against central differences. *Open since June 2026.*

**There is no JAX backend yet.**
``gbgpu/jax/`` has the source, the response and the kernels, and nothing registers a ``gbgpu_jax`` backend:
``jax/wrappers.py``, ``jax/wdm/computation_group.py`` and ``GPU_RECOMMENDED_WITH_JAX`` wait for it. Two
leftovers import a source that has moved to BBHx and fail: ``sobbh_run_wave_tdi`` in
``jax/tdi_on_the_fly.py`` and ``SOBBHTDIonTheFlyWrapJAX`` in ``jax/wrappers.py``.
``_phitilde_window`` in ``jax/wdm/fast_inner_heterodyne.py`` was never written.
*To settle it:* register the backend with the method names of the C++ ones, and test each kernel against
them. *Open since June 2026.*

Build and tests
---------------

**Is the output directory for editable installs needed?**
``cutils/CMakeLists.txt`` puts the compiled modules in another place for an editable install. This came
with the template of the build.
*To settle it:* leave it out and try an editable install. lisatools has the same question.
*Open since 2025.*

**The first tutorial does not run.**
``examples/GBGPU_tutorial.ipynb`` makes ``GBGPU`` without orbits, and stops there. Its part on the information
matrix needs more than new arguments: ``eps`` is one absolute step for all parameters now, so the
amplitude and the frequency derivatives have to be scaled with ``parameter_transforms``. The names of the
hooks for new waveforms have changed too.
*To settle it:* rewrite these cells and run the notebook in a workflow. *Open since June 2026.*

**Two old tests check little.**
``tests/test_gbgpu.py`` and ``tests/test_thirdbody.py`` look for numbers that are not ``nan``, mostly.
*To settle it:* compare with recorded values. *Open since December 2026.*

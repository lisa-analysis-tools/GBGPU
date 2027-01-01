GB likelihoods in the global fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This page is for readers who run or change the global fit of ``lisatools`` ("GB" stands for galactic binary). To use
the likelihoods on their own, work through the tutorial :doc:`../fast_likelihood_tutorial` first.

Two sets of classes
-------------------

GBGPU has two sets of classes for galactic binaries. Both use the response of ``lisatools`` and the orbits that you
pass in, so the arms of LISA can be unequal and change with time.

* :class:`gbgpu.gbgpu.GBGPU` (:doc:`main`, :doc:`derivedwaves`): waveforms in the frequency domain
  (:meth:`~gbgpu.gbgpu.GBGPUBase.run_wave`), and likelihoods, global templates and information matrices with them.
  Array code, simple to call and to extend.
* The computation objects (:doc:`computations`): compiled code that makes the template and the inner product in one go,
  for many likelihoods of the same data. They work on data in wavelets (the WDM domain) or in the frequency domain.

The global fit uses the second set, in wavelets.

Who computes what
-----------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Task in the fit
     - Class
   * - Births and deaths of sources, and the templates that are added to the model or taken out
     - :class:`~gbgpu.gblookupcomputations.GBLookupWDMComputations`. It reads the wavelet coefficients from a table
       that is computed once. With ``GB_LIKELIHOOD=chunked``, :class:`~gbgpu.gbcomps.GBWDMComputations` computes them
       each time.
   * - Many small steps of one source, while all others stay as they are (an *in-model block*)
     - :class:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations`, around a reference for each source
   * - Swaps between temperatures
     - the chunked heterodyne of :class:`~gbgpu.gbcomps.GBWDMComputations`
   * - The F-statistic, which finds places for new sources
     - :meth:`GBSignalHetComputations.get_fstat_ll_wdm
       <gbgpu.gbsignalhetcomputations.GBSignalHetComputations.get_fstat_ll_wdm>`; with ``FSTAT_USE_SIGHET=0`` the
       chunked heterodyne
   * - The information matrices that shape the steps
     - :meth:`GBLookupComputations.information_matrix
       <gbgpu.gblookupcomputations.GBLookupComputations.information_matrix>`

The verification binaries (VGB) use the same classes in the same way.

How the pieces are built
------------------------

1. ``lisatools.globalfit.stock.erebor.gb.build_gb_wdm_comp`` makes the object of the first row, on the grid and the
   orbits of the run.
2. ``lisatools.globalfit.stock.erebor.gb.build_sighet_engine`` wraps it with
   :meth:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations.for_band_engine`. The result passes everything that it
   does not do itself on to the first object.
3. ``lisatools.globalfit.moves.gbbands.make_routed_band_engine`` calls
   :func:`~gbgpu.gb_likelihood.make_band_likelihood_engine`, which returns a
   :class:`~gbgpu.gb_likelihood.WDMBandLikelihoodEngine`. The moves of the fit talk to this one.

An in-model block starts with :meth:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations.setup_in_model`, which
computes the references, and ends with
:meth:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations.clear_in_model`. Between the two, ``get_ll_wdm`` with a
``data_index`` uses the references. The score is the signal heterodyne plus a small constant for each reference, the
*anchor*: the difference to the exact likelihood at the reference itself.

Settings
--------

The arguments of :meth:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations.for_band_engine` come from the fields
``sighet_*`` of the settings classes ``GBSettings`` and ``VGBSettings`` of ``lisatools``. The same names in capitals
are environment variables. The ones that depend on the data:

* ``SIGHET_NT_LAYER``, the number of times at which the slow ratio is taken: one for about 36 hours of data, 240 for a
  year. It has to divide the number of time pixels.
* ``SIGHET_TUKEY_ALPHA``, the part of the data under the smooth start and end, 0.01. The time cut off at each end has to
  be at least as long as that.

The variables that the class itself reads are in the documentation of the module
:mod:`gbgpu.gbsignalhetcomputations` (:doc:`computations`).

Parameters and frames
---------------------

Every computation object takes rows of nine parameters,
``(amp, f0 [Hz], fdot [Hz/s], fddot [Hz/s^2], phi0, iota, psi, lam, beta)``, with angles in rad.

**The sky.** ``lam`` and ``beta`` are in the frame of the positions of the spacecraft. The global fit makes its orbits
with ``frame="icrs"``, so they are the right ascension and the declination there. With ecliptic orbits they are the
ecliptic longitude and latitude. ``convert_to_ra_dec=True`` is an old conversion from ecliptic to ICRS coordinates; do
not use it in new code.

**The phase.** The templates of :class:`~gbgpu.gbgpu.GBGPU` carry ``exp(+i phi0)``. The LISA Data Challenges, JaxGB and
the computation objects carry ``exp(-i phi0)``. So with the same parameters the phase of the two differs, and for a
binary seen from above (``iota = 0``) the combination that matters is ``phi0 + 2 psi`` in :class:`~gbgpu.gbgpu.GBGPU`
and ``phi0 - 2 psi`` in the others. To compare them, use ``GBGPU(flip_ref_phase=True)``, which takes ``phi0`` in the
convention of the LISA Data Challenges in every method. The arrays that you pass are not changed.

Choosing the backend
--------------------

Pass ``force_backend`` when you make an object: ``"cpu"``, ``"cuda12x"``, ``"cuda13x"``, or ``"gpu"`` for the first GPU
backend that works (:doc:`backends`). Without it, a GPU is taken if there is one, else the CPU.

* Objects that are built from another one take its backend and have no such argument:
  :class:`~gbgpu.gblookupcomputations.GBLookupComputations` and
  :meth:`~gbgpu.gbsignalhetcomputations.GBSignalHetComputations.for_band_engine`.
* The constructor ``GBSignalHetComputations(...)`` itself is for checks on a CPU. Give it ``force_backend="cpu"``; it
  does not work without. Use ``for_band_engine`` for everything else.
* :class:`~gbgpu.gbgpu.GBGPU` and :class:`~gbgpu.thirdbody.GBGPUThirdBody` need ``orbits``.

.. code-block:: python

    from lisatools.detector import EqualArmlengthOrbits
    from gbgpu.gbgpu import GBGPU

    gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")

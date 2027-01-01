Extending GBGPU Waveforms
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`gbgpu.gbgpu.GBGPUBase` (documented in :doc:`main`) makes the waveform. A derived class adds an
effect that changes the phase of the signal, with up to three methods that
:meth:`~gbgpu.gbgpu.GBGPUBase.run_wave` calls. Each has a default, which does nothing:

* ``prepare_additional_args(*args)``: converts the extra per-binary parameters given to
  ``run_wave`` after the nine GB ones and returns them as a tuple (``add_args``);
* ``special_get_N(amp, f0, T, *args, oversample=1)``: points per waveform when ``run_wave``
  gets no ``N``. The extra phase must not change much between two of these points;
* ``add_to_phasing(phase, f0, fdot, fddot, t, *add_args)``: returns the phase of the signal with the
  extra phase. ``phase`` and ``t`` have the shape ``(num_bin, 1, number of times)``; ``t`` is the
  time from the start of the observation, at the Sun.

.. code-block:: python

    import numpy as np
    from gbgpu.gbgpu import GBGPUBase


    class Wobble(GBGPUBase):
        """A binary whose phase swings by ``depth`` radians with a period of ``days``."""

        def prepare_additional_args(self, depth, days):
            return self.xp.atleast_1d(depth), 2 * np.pi / (86400.0 * self.xp.atleast_1d(days))

        def add_to_phasing(self, phase, f0, fdot, fddot, t, depth, omega):
            return phase + depth[:, None, None] * self.xp.sin(omega[:, None, None] * t)

The response takes the frequency from the phase, so there is no hook for the frequency (until version 1.2:
``shift_frequency``). ``run_wave``, ``inject_signal`` and ``information_matrix`` take the extra parameters.
The likelihood methods and ``generate_global_template`` take the nine base parameters only. The waveform models that
already extend the base are described below.

Third-body inclusion
--------------------

:class:`gbgpu.thirdbody.GBGPUThirdBody` adds a third body on a long outer orbit around the
inner binary: the velocity along the line of sight shifts the frequency, and that adds to the phase.
This waveform was first built in
`arXiv:1806.00500 <https://arxiv.org/abs/1806.00500>`_ (Robson et al. 2018). Please cite
it, as well as the other references (the ``citation`` property), if you use
this waveform.

.. automodule:: gbgpu.thirdbody

Third-body waveform
*******************

.. autoclass:: gbgpu.thirdbody.GBGPUThirdBody
    :members:
    :show-inheritance:

Third-body utility functions
****************************

:func:`~gbgpu.thirdbody.third_body_factors` and :func:`~gbgpu.thirdbody.get_T2` convert
physical triple parameters to the ``(A2, varpi, T2)`` inputs.

.. autofunction:: gbgpu.thirdbody.third_body_factors

.. autofunction:: gbgpu.thirdbody.get_T2

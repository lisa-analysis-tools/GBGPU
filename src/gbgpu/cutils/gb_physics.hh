#ifndef __GB_PHYSICS_HH__
#define __GB_PHYSICS_HH__

// gb_physics.hh -- phase, frequency, frequency derivative and amplitude of a galactic binary as
// functions of the time t_diff = t - t_ref from its reference epoch. GBTDIonTheFly (the
// TDI-on-the-fly response) and GBDFFRSource (the DFFR response) both evaluate these, so the two
// responses share one model.
// LDC convention: phi0 enters with a leading minus sign, and the amplitude grows as
// A0 (1 + (2/3) (fdot / f0) t_diff).
// * Templates on the number type: double, or the dual numbers of LAT's lat_dffr_dual.hh, with
// * which the DFFR build carries the derivatives of the analytic Fisher matrix.

#include "gbt_global.h"  // CUDA_CALLABLE_MEMBER

#include <cmath>

template <class Real>
CUDA_CALLABLE_MEMBER inline Real gb_phase(const Real &f0, const Real &fdot, const Real &fddot,
                                          const Real &phi0, const Real &t_diff) {
  return -phi0 + 2 * M_PI * (f0 * t_diff
                             + 0.5 * fdot * t_diff * t_diff
                             + (1.0 / 6.0) * fddot * t_diff * t_diff * t_diff);
}

template <class Real>
CUDA_CALLABLE_MEMBER inline Real gb_frequency(const Real &f0, const Real &fdot, const Real &fddot,
                                              const Real &t_diff) {
  return f0 + fdot * t_diff + 0.5 * fddot * t_diff * t_diff;
}

template <class Real>
CUDA_CALLABLE_MEMBER inline Real gb_frequency_derivative(const Real &fdot, const Real &fddot,
                                                         const Real &t_diff) {
  return fdot + fddot * t_diff;
}

// The amplitude over its value A0 at the reference epoch.
template <class Real>
CUDA_CALLABLE_MEMBER inline Real gb_amplitude_ratio(const Real &f0, const Real &fdot, const Real &t_diff) {
  return 1.0 + (2.0 / 3.0) * fdot / f0 * t_diff;
}

// d ln A / dt at t_diff.
template <class Real>
CUDA_CALLABLE_MEMBER inline Real gb_amplitude_log_slope(const Real &f0, const Real &fdot, const Real &t_diff) {
  const Real chirp_fraction = (2.0 / 3.0) * fdot / f0;
  return chirp_fraction / (1.0 + chirp_fraction * t_diff);
}

#endif  // __GB_PHYSICS_HH__

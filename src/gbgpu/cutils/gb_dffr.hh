#ifndef __GB_DFFR_HH__
#define __GB_DFFR_HH__

// gb_dffr.hh -- the DFFR response of galactic binaries: GBDFFRSource, the galactic-binary source
// model of LAT's DFFR tile (lat_dffr_kernels.hh), and the host entry points defined in gb_dffr.cu
// on that tile. The binding
// exposes them as the gb_dffr_* methods of GBComputationGroupWrap, next to the gb_stft_* methods of
// the existing response, and the consumers are the same: get_ll, fill_global, swap_ll, the
// F-statistic and both gradients. The response reads the kinematics table of the grid instead of
// the orbits, and the TDI generation (1 or 2) instead of a TDIConfig. rows_per_pass of the
// two-template consumers is 32 or 16 on the GPU; the CPU uses one row.

#include "gbt_global.h"        // cmplx
#include "Detector.hpp"        // KinematicsTable
#include "domains.hpp"         // STFTFresnel, STFTDomain
#include "gb_physics.hh"      // gb_phase, gb_frequency, gb_amplitude_ratio
#include "lat_dffr_kernels.hh" // the source-model contract and the tile

#include <cmath>
#include <cstddef>
#include <utility>

// The galactic-binary source model of the DFFR response: the contract of lat_dffr_kernels.hh for
// the nine parameters (amp, f0, fdot, fddot, phi0, iota, psi, lam, beta) of GBTDIonTheFly, with
// one component. The phase and amplitude come from gb_physics.hh, which GBTDIonTheFly evaluates
// too, and the strain is that of LISATDIonTheFly::get_hp_hc:
//   h+ = -A (1 + cos^2 iota) cos(Phi),  hx = -2 A cos(iota) sin(Phi),  rotated by 2 psi.
struct GBDFFRSource {
  static constexpr int num_components = 1;
  static constexpr int num_params = 9;
  // * A, phi0, iota and psi: the amplitude, polarisation weights and the phase offset enter only the
  // * link amplitudes and the phasors, never a frequency or chirp rate.
  static constexpr unsigned reception_invariant_params = (1u << 0) | (1u << 4) | (1u << 5) | (1u << 6);
  // * For the analytic Fisher matrix (lat_dffr_analytic_fisher.hh): h is proportional to A, and to exp(-i phi0),
  // * since the phase carries -phi0 (gb_phase); their derivatives are h / A and -i h.
  static constexpr int amplitude_param = 0;
  static constexpr int phase_param = 4;
  static constexpr double phase_sign = -1.0;

  // The launch inputs of the model: the epoch of the parameters, in the time frame of the orbits.
  struct Model {
    double t_ref;
  };

  // * In double, or in the dual numbers of the analytic Fisher matrix; the epoch is no parameter.
  template <class Real>
  struct ConstantsOf {
    DFFRSourceGeometryOf<Real> geometry;
    Real amplitude;
    Real frequency;
    Real frequency_derivative;
    Real frequency_second_derivative;
    Real initial_phase;
    Real plus_weight;
    Real cross_weight;
    double time_reference;
  };
  using Constants = ConstantsOf<double>;

  template <class Real>
  CUDA_DEVICE static void load(ConstantsOf<Real> *source, const Model &model, const Real *params) {
    source->amplitude = params[0];
    source->frequency = params[1];
    source->frequency_derivative = params[2];
    source->frequency_second_derivative = params[3];
    source->initial_phase = params[4];
    dffr_fill_source_geometry(&source->geometry, params[6], params[7], params[8]);
    // * LAT's strain factor -2 folds into the two polarisation weights; it cancels in the
    // * envelope slope, which is a logarithmic derivative.
    const Real cos_inclination = dffr_cos(params[5]);
    source->plus_weight = DFFR_LAT_STRAIN_FACTOR * 0.5 * (1.0 + cos_inclination * cos_inclination);
    source->cross_weight = DFFR_LAT_STRAIN_FACTOR * cos_inclination;
    source->time_reference = model.t_ref;
  }

  template <class Real>
  CUDA_DEVICE static double time_reference(const ConstantsOf<Real> &source) {
    return source.time_reference;
  }

  template <class Real>
  CUDA_DEVICE static Real amplitude(const ConstantsOf<Real> &source) { return source.amplitude; }

  template <class Real>
  CUDA_DEVICE static Real plus_weight(const ConstantsOf<Real> &source, int component) {
    (void)component;
    return source.plus_weight;
  }

  template <class Real>
  CUDA_DEVICE static Real cross_weight(const ConstantsOf<Real> &source, int component) {
    (void)component;
    return source.cross_weight;
  }

  template <class Real>
  CUDA_DEVICE static DFFRQuadPhaseExpansionOf<Real> expand(const ConstantsOf<Real> &source, int component,
                                                           const Real &retarded_time) {
    (void)component;
    DFFRQuadPhaseExpansionOf<Real> expansion;
    expansion.reference_phase =
        gb_phase(source.frequency, source.frequency_derivative,
                 source.frequency_second_derivative, source.initial_phase, retarded_time);
    expansion.instantaneous_frequency =
        gb_frequency(source.frequency, source.frequency_derivative,
                     source.frequency_second_derivative, retarded_time);
    expansion.frequency_rate = gb_frequency_derivative(
        source.frequency_derivative, source.frequency_second_derivative, retarded_time);
    expansion.amplitude_ratio =
        gb_amplitude_ratio(source.frequency, source.frequency_derivative, retarded_time);
    return expansion;
  }

  template <class Real>
  CUDA_DEVICE static Real amplitude_log_slope(const ConstantsOf<Real> &source, int component,
                                              double midpoint_offset) {
    (void)component;
    return gb_amplitude_log_slope(source.frequency, source.frequency_derivative, Real(midpoint_offset));
  }
};

// The time nodes of a call (LAT's lat_dffr_chebyshev_nodes.hh): degree 0 runs the direct response; otherwise the
// degree of the interpolant, the longest panel in days, the tolerance of the panel estimate and the guard bins of the
// node band. get_ll, fill_global and the F-statistic run, per chunk of `chunk` sources, the node kernel into the
// scratch and then their own kernel; the scratch holds node_sums (chunk times the sums per source of
// gb_dffr_time_nodes_sizes_wrap) and node_start, node_width, uses_nodes and estimate (chunk * num_panels each). The
// Fisher matrix and the diagnostics need no scratch.
struct GBDFFRTimeNodeCall {
  int degree;
  double max_panel_days;
  double tolerance;
  int guard_bins;
  cmplx *node_sums;
  int *node_start;
  int *node_width;
  int *uses_nodes;
  double *estimate;
  int chunk;
  size_t node_sums_size;  // complex values node_sums holds
  size_t panel_values;    // values each of node_start, node_width, uses_nodes and estimate holds at least
};

void gb_dffr_get_ll_wrap(
    cmplx *d_h_out, cmplx *h_h_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes);

void gb_dffr_fill_global_wrap(
    cmplx *template_fill,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, double *factors_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes);

void gb_dffr_swap_ll_wrap(
    cmplx *d_h_add_out, cmplx *d_h_remove_out,
    cmplx *add_add_out, cmplx *remove_remove_out, cmplx *add_remove_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_add_all, double *params_remove_all,
    int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds);

void gb_dffr_get_fstat_ll_wrap(
    double *N_re_out, double *N_im_out,
    double *M_re_out, double *M_im_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds);

// The F-statistic from the two templates T+ and Tx (dffr_get_fstat of lat_dffr_kernels.hh): N,
// the upper triangle of M and 2F per binary. With time nodes one set of node sums per panel serves
// T+ and Tx, and the launch takes 16 or 32 rows per pass from the layout and the device, whatever
// rows_per_pass says.
void gb_dffr_get_fstat_terms_wrap(
    double *projections_out, double *overlaps_out, double *two_f_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes);

void gb_dffr_get_ll_grad_wrap(
    double *grad_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    double *param_eps,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds);

void gb_dffr_swap_ll_grad_wrap(
    double *grad_add_out, double *grad_remove_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_add_all, double *params_remove_all,
    int *data_index_all, int *noise_index_all,
    double *param_eps_add, double *param_eps_remove,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds);

// The Fisher matrices (num_bin, num_derivs, num_derivs) with the estimator of
// gb_stft_information_matrix: steps param_eps[inds[d]], four-point stencil or two-point with
// easy_central_difference. rows_per_pass is 4 or 8 on the GPU; the CPU uses one row.
void gb_dffr_information_matrix_wrap(
    double *info_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *noise_index_all, int *inds, double *param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    bool easy_central_difference, int rows_per_pass, int *start_freq_inds);

// The analytic Fisher matrices (num_bin, num_derivs, num_derivs) of LAT's lat_dffr_analytic_fisher.hh: every
// derivative from the dual-number tables and the moments M0 to M3 of the midpoint series, on each row's own band.
// param_eps[inds[d]] <= 0 freezes derivative d (zero row and column); a positive step only marks it active.
// rows_per_pass is 16 or 32 on the GPU; the CPU uses one row. tables (table_values doubles, device memory on the GPU)
// holds the derivative tables of a chunk of sources, gb_dffr_analytic_table_bytes_wrap bytes each, plus 16 bytes for
// the guard of the launch; the sources run in chunks of the most that fit. With time nodes (degree above 0) the moments
// come from the time nodes, at 16 rows per pass only.
// ! Raises std::invalid_argument when a reception state lies beyond the midpoint series (LAT_MIDPOINT_SERIES_LIMIT),
// ! one source's tables and the guard do not fit, or time nodes come with 32 rows per pass.
void gb_dffr_analytic_information_matrix_wrap(
    double *info_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *noise_index_all, int *inds, double *param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays, int rows_per_pass, const GBDFFRTimeNodeCall &time_nodes,
    int *start_freq_inds, double *tables, size_t table_values);

// Bytes of the derivative tables of one source for gb_dffr_analytic_information_matrix_wrap with the same arguments.
size_t gb_dffr_analytic_table_bytes_wrap(
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft, int *inds, double *param_eps,
    int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays, int rows_per_pass);

// Diagnostics: the compact template (num_bin, 3, NT, 2 n_side_bins + 1) with the band starts
// (num_bin, NT), and every bin-independent quantity of the segment table.
void gb_dffr_fill_template_wrap(
    cmplx *template_out, int *start_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays);

void gb_dffr_segment_table_wrap(
    double *effective_frequency, double *chirp_rate, cmplx *reference_phasor,
    cmplx *link_amplitude, cmplx *envelope_slope, cmplx *emission_phasor,
    double *emission_frequency, cmplx *tdi_weights, int *start_freq_ind,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays);

// The time nodes of a call on the grid of the other arguments (degree above 0; the scratch is not read): panels and
// complex node sums per source in the scratch, and the dynamic shared memory of a template of the time-node get_ll
// kernel with the blocks of it that one SM of the current device holds (0 when a block does not fit, -1 on the CPU).
// ! Raises std::invalid_argument for time nodes the grid cannot take (lat_chebyshev_nodes, dffr_time_nodes).
void gb_dffr_time_nodes_sizes_wrap(
    int *num_panels, size_t *sums_per_source, size_t *arena_bytes, int *blocks_per_sm,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    int nparams, double t_ref, int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays, const GBDFFRTimeNodeCall &time_nodes);

// Diagnostic: the panel decisions of a batch, (num_bin, num_panels) each.
void gb_dffr_time_nodes_panels_wrap(
    int *node_start, int *node_width, int *uses_nodes, double *estimate,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays, const GBDFFRTimeNodeCall &time_nodes);

// Diagnostic: the layout the kernels form, on the host: the first segment of every panel and the segment count
// (num_panels + 1), the node segments, the interpolation weights of every segment on the nodes of its panel and the
// weights of the leading Chebyshev coefficient, [panel or segment][node]. panel_values is the size of
// panel_first_row, node_values the least size of the other three; returns (num_panels, num_nodes).
// ! Raises std::invalid_argument for arrays smaller than num_time_segments + 1 and num_time_segments times the most
// ! nodes per panel.
std::pair<int, int> gb_dffr_time_nodes_layout_wrap(
    int *panel_first_row, size_t panel_values, int *node_rows, double *weights, double *leading_weights,
    size_t node_values, int num_time_segments, double segment_duration, int degree, double max_panel_days);

#endif  // __GB_DFFR_HH__

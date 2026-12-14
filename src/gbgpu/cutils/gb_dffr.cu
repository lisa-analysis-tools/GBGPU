// gb_dffr.cu -- the DFFR response of galactic binaries: the gb_dffr_* entry points of gb_dffr.hh,
// which instantiate LAT's DFFR tile (lat_dffr_kernels.hh) and the STFT consumers
// (lat_stft_kernels.hh) with GBDFFRSource of gb_dffr.hh. A translation unit of its own, so that
// the unit of the existing response, gb_tdi_on_the_fly.cu, compiles as before.

#include "gb_dffr.hh"
#include "lat_dffr_analytic_fisher.hh"
#include "lat_dffr_chebyshev_nodes.hh"
#include "lat_dffr_kernels.hh"

#include <stdexcept>
#include <string>
#include <vector>

namespace {

// * The tile of either window; DFFR_WINDOW_DISPATCH takes the one of a launch's settings.
template <int Rows, bool SymmetricWindow>
using GBDFFRTile = DFFRTile<GBDFFRSource, Rows, SymmetricWindow>;

// Launch inputs of the galactic-binary tile, with the checks of dffr_tile_inputs and the parameter
// count. Host only.
DFFRTileInputs<GBDFFRSource> gb_dffr_inputs(KinematicsTable *kinematics, STFTFresnel *fresnel,
                                            STFTDomain *stft, int nparams, double t_ref,
                                            int n_side_bins, int tdi_generation,
                                            bool linear_envelope, bool first_order_delays,
                                            STFTDomain **stft_launch)
{
    if (nparams != GBDFFRSource::num_params)
        throw std::invalid_argument("gb_dffr: a galactic binary has 9 parameters, got " +
                                    std::to_string(nparams) + ".");
    GBDFFRSource::Model model;
    model.t_ref = t_ref;
    return dffr_tile_inputs<GBDFFRSource>(fresnel, stft, kinematics, model, n_side_bins,
                                          tdi_generation, linear_envelope, first_order_delays,
                                          stft_launch);
}

// * True for the 16-row tile of the two-template consumers, whose default is 32 rows; on the CPU
// * both are one row.
bool gb_dffr_half_rows(int rows_per_pass)
{
    if (rows_per_pass != 16 && rows_per_pass != 32)
        throw std::invalid_argument("gb_dffr: rows_per_pass must be 16 or 32, got " +
                                    std::to_string(rows_per_pass) + ".");
    return rows_per_pass == 16;
}

// * True for the 8-row Fisher tables, whose default is 4 rows; on the CPU both are one row.
bool gb_dffr_fisher_double_rows(int rows_per_pass)
{
    if (rows_per_pass != 4 && rows_per_pass != 8)
        throw std::invalid_argument("gb_dffr: rows_per_pass of the Fisher matrix must be 4 or 8, "
                                    "got " + std::to_string(rows_per_pass) + ".");
    return rows_per_pass == 8;
}

// * The time-node tile of either window; DFFR_WINDOW_DISPATCH takes the one of a launch's settings.
template <bool SymmetricWindow>
using GBDFFRTimeNodeTile = DFFRTimeNodeTile<GBDFFRSource, DFFR_TIME_NODES_ROWS_PER_PASS, SymmetricWindow>;

// The time nodes of a call on the grid of `settings`, checked. Host only.
DFFRTimeNodes gb_dffr_time_nodes(const DFFRSettings &settings, const GBDFFRTimeNodeCall &call)
{
    return dffr_time_nodes(settings.num_time_segments, settings.segment_duration, call.degree,
                           call.max_panel_days, call.tolerance, call.guard_bins);
}

// Launch inputs of the time-node tile from those of the direct tile. Host only.
DFFRTimeNodeTileInputs<GBDFFRSource> gb_dffr_time_node_inputs(const DFFRTileInputs<GBDFFRSource> &inputs,
                                                              const GBDFFRTimeNodeCall &call)
{
    return dffr_time_node_tile_inputs<GBDFFRSource>(inputs, gb_dffr_time_nodes(inputs.settings, call));
}

// The node kernel's output of one chunk from the scratch of a call. Host only.
// ! Raises std::invalid_argument for an empty chunk or arrays that do not hold the chunk's sums and panels.
DFFRTimeNodePanelOutput gb_dffr_time_node_scratch(const GBDFFRTimeNodeCall &call,
                                                  const DFFRTimeNodeTileInputs<GBDFFRSource> &inputs)
{
    const size_t chunk = (call.chunk > 0) ? static_cast<size_t>(call.chunk) : 0;
    const size_t sums = chunk * static_cast<size_t>(inputs.nodes.num_panels) *
                        dffr_time_nodes_sums_per_panel(inputs.nodes.num_nodes, inputs.band_capacity);
    if (chunk == 0 || call.node_sums == nullptr || call.node_start == nullptr || call.node_width == nullptr ||
        call.uses_nodes == nullptr || call.estimate == nullptr || call.node_sums_size < sums ||
        call.panel_values < chunk * static_cast<size_t>(inputs.nodes.num_panels))
        throw std::invalid_argument("gb_dffr: the time-node scratch must hold the node sums and the panels of " +
                                    std::to_string(call.chunk) + " sources (gb_dffr_time_nodes_sizes).");
    return DFFRTimeNodePanelOutput{call.node_start, call.node_width, call.uses_nodes, call.estimate,
                                   call.node_sums};
}

// The time-node F-statistic of one window, with passes of 32 rows where the layout and the device allow them.
template <bool SymmetricWindow>
void gb_dffr_time_nodes_fstat_launch(
    double *projections_out, double *overlaps_out, double *two_f_out,
    const DFFRTimeNodeTileInputs<GBDFFRSource> &inputs, STFTDomain *stft_launch,
    double *params_all, int *data_index_all, int *noise_index_all, int num_bin, int nparams,
    int *start_freq_inds, const DFFRTimeNodePanelOutput &scratch, int chunk)
{
    if (dffr_time_nodes_fstat_long_passes<GBDFFRSource, SymmetricWindow>(inputs))
        dffr_time_nodes_fstat_launch<GBDFFRSource, DFFR_ROWS_PER_PASS, SymmetricWindow>(
            projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all, data_index_all,
            noise_index_all, num_bin, nparams, start_freq_inds, scratch, chunk);
    else
        dffr_time_nodes_fstat_launch<GBDFFRSource, DFFR_TIME_NODES_ROWS_PER_PASS, SymmetricWindow>(
            projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all, data_index_all,
            noise_index_all, num_bin, nparams, start_freq_inds, scratch, chunk);
}

}  // namespace

// ! Each entry point checks its arguments before it returns on an empty batch, and launches
// ! nothing for zero sources: a grid of zero blocks is an error on the GPU.

void gb_dffr_get_ll_wrap(
    cmplx *d_h_out, cmplx *h_h_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    if (time_nodes.degree > 0) {
        const auto node_inputs = gb_dffr_time_node_inputs(inputs, time_nodes);
        if (num_bin < 1)
            return;
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            dffr_time_nodes_get_ll_launch<GBDFFRTimeNodeTile<symmetric_window>>(
                d_h_out, h_h_out, node_inputs, stft_launch, params_all, data_index_all,
                noise_index_all, num_bin, nparams, n_side_bins, start_freq_inds,
                gb_dffr_time_node_scratch(time_nodes, node_inputs), time_nodes.chunk));
        return;
    }
    if (num_bin < 1)
        return;
    DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
        stft_get_ll_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
            d_h_out, h_h_out, inputs, stft_launch, params_all, data_index_all, noise_index_all,
            num_bin, nparams, n_side_bins, start_freq_inds));
}

void gb_dffr_fill_global_wrap(
    cmplx *template_fill,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, double *factors_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    // ? The STFT grid is the active band, so the fill writes the active-band layout.
    if (time_nodes.degree > 0) {
        const auto node_inputs = gb_dffr_time_node_inputs(inputs, time_nodes);
        if (num_bin < 1)
            return;
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            dffr_time_nodes_fill_global_launch<GBDFFRTimeNodeTile<symmetric_window>>(
                template_fill, node_inputs, stft_launch, params_all, data_index_all, factors_all,
                num_bin, nparams, n_side_bins, true, start_freq_inds,
                gb_dffr_time_node_scratch(time_nodes, node_inputs), time_nodes.chunk));
        return;
    }
    if (num_bin < 1)
        return;
    DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
        stft_fill_global_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
            template_fill, inputs, stft_launch, params_all, data_index_all, factors_all, num_bin,
            nparams, n_side_bins, true, start_freq_inds));
}

void gb_dffr_swap_ll_wrap(
    cmplx *d_h_add_out, cmplx *d_h_remove_out,
    cmplx *add_add_out, cmplx *remove_remove_out, cmplx *add_remove_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_add_all, double *params_remove_all,
    int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    const bool half_rows = gb_dffr_half_rows(rows_per_pass);
    if (num_bin < 1)
        return;
    if (half_rows)
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_swap_ll_launch<GBDFFRTile<DFFR_ROWS_PER_PASS_HALF, symmetric_window>>(
                d_h_add_out, d_h_remove_out, add_add_out, remove_remove_out, add_remove_out,
                inputs, stft_launch, params_add_all, params_remove_all, data_index_all,
                noise_index_all, num_bin, nparams, n_side_bins, start_freq_inds));
    else
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_swap_ll_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
                d_h_add_out, d_h_remove_out, add_add_out, remove_remove_out, add_remove_out,
                inputs, stft_launch, params_add_all, params_remove_all, data_index_all,
                noise_index_all, num_bin, nparams, n_side_bins, start_freq_inds));
}

void gb_dffr_get_fstat_ll_wrap(
    double *N_re_out, double *N_im_out,
    double *M_re_out, double *M_im_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    const bool half_rows = gb_dffr_half_rows(rows_per_pass);
    if (num_bin < 1)
        return;
    if (half_rows)
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_get_fstat_ll_launch<GBDFFRTile<DFFR_ROWS_PER_PASS_HALF, symmetric_window>>(
                N_re_out, N_im_out, M_re_out, M_im_out, inputs, stft_launch, params_all,
                data_index_all, noise_index_all, num_bin, nparams, n_side_bins, start_freq_inds));
    else
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_get_fstat_ll_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
                N_re_out, N_im_out, M_re_out, M_im_out, inputs, stft_launch, params_all,
                data_index_all, noise_index_all, num_bin, nparams, n_side_bins, start_freq_inds));
}

void gb_dffr_get_fstat_terms_wrap(
    double *projections_out, double *overlaps_out, double *two_f_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds, const GBDFFRTimeNodeCall &time_nodes)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    const bool half_rows = gb_dffr_half_rows(rows_per_pass);
    if (time_nodes.degree > 0) {
        const auto node_inputs = gb_dffr_time_node_inputs(inputs, time_nodes);
        if (num_bin < 1)
            return;
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            gb_dffr_time_nodes_fstat_launch<symmetric_window>(
                projections_out, overlaps_out, two_f_out, node_inputs, stft_launch, params_all,
                data_index_all, noise_index_all, num_bin, nparams, start_freq_inds,
                gb_dffr_time_node_scratch(time_nodes, node_inputs), time_nodes.chunk));
        return;
    }
    if (num_bin < 1)
        return;
    if (half_rows)
        dffr_get_fstat<GBDFFRSource, DFFR_ROWS_PER_PASS_HALF>(
            projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all,
            data_index_all, noise_index_all, num_bin, nparams, start_freq_inds);
    else
        dffr_get_fstat<GBDFFRSource, DFFR_ROWS_PER_PASS>(
            projections_out, overlaps_out, two_f_out, inputs, stft_launch, params_all,
            data_index_all, noise_index_all, num_bin, nparams, start_freq_inds);
}

void gb_dffr_get_ll_grad_wrap(
    double *grad_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *data_index_all, int *noise_index_all,
    double *param_eps,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int *start_freq_inds)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    if (num_bin < 1)
        return;
    DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
        stft_get_ll_grad_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
            grad_out, inputs, stft_launch, params_all, data_index_all, noise_index_all, param_eps,
            num_bin, nparams, n_side_bins, start_freq_inds));
}

void gb_dffr_swap_ll_grad_wrap(
    double *grad_add_out, double *grad_remove_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_add_all, double *params_remove_all,
    int *data_index_all, int *noise_index_all,
    double *param_eps_add, double *param_eps_remove,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, int *start_freq_inds)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    const bool half_rows = gb_dffr_half_rows(rows_per_pass);
    if (num_bin < 1)
        return;
    if (half_rows)
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_swap_ll_grad_launch<GBDFFRTile<DFFR_ROWS_PER_PASS_HALF, symmetric_window>>(
                grad_add_out, grad_remove_out, inputs, stft_launch, params_add_all,
                params_remove_all, data_index_all, noise_index_all, param_eps_add,
                param_eps_remove, num_bin, nparams, n_side_bins, start_freq_inds));
    else
        DFFR_WINDOW_DISPATCH(inputs.settings.sampled_window,
            stft_swap_ll_grad_launch<GBDFFRTile<DFFR_ROWS_PER_PASS, symmetric_window>>(
                grad_add_out, grad_remove_out, inputs, stft_launch, params_add_all,
                params_remove_all, data_index_all, noise_index_all, param_eps_add,
                param_eps_remove, num_bin, nparams, n_side_bins, start_freq_inds));
}

void gb_dffr_information_matrix_wrap(
    double *info_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *noise_index_all, int *inds, double *param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    bool easy_central_difference, int rows_per_pass, int *start_freq_inds)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    const bool double_rows = gb_dffr_fisher_double_rows(rows_per_pass);
    // ? The launcher checks inds and the counts before it returns on an empty batch.
    if (double_rows)
        dffr_information_matrix<GBDFFRSource, DFFR_FISHER_ROWS_PER_PASS_DOUBLE>(
            info_out, inputs, stft_launch, params_all, noise_index_all, inds, param_eps, num_bin,
            nparams, num_derivs, easy_central_difference, start_freq_inds);
    else
        dffr_information_matrix<GBDFFRSource, DFFR_FISHER_ROWS_PER_PASS>(
            info_out, inputs, stft_launch, params_all, noise_index_all, inds, param_eps, num_bin,
            nparams, num_derivs, easy_central_difference, start_freq_inds);
}

void gb_dffr_analytic_information_matrix_wrap(
    double *info_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int *noise_index_all, int *inds, double *param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays, int rows_per_pass, const GBDFFRTimeNodeCall &time_nodes,
    int *start_freq_inds, double *tables, size_t table_values)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    unsigned char *table_space = reinterpret_cast<unsigned char *>(tables);
    const size_t table_bytes = table_values * sizeof(double);
    DFFRTimeNodes nodes{};
    const DFFRTimeNodes *nodes_used = nullptr;
    if (time_nodes.degree > 0) {
        nodes = gb_dffr_time_nodes(inputs.settings, time_nodes);
        nodes_used = &nodes;
    }
    // ? The launcher checks inds and the counts before it returns on an empty batch.
    if (gb_dffr_half_rows(rows_per_pass))
        dffr_analytic_information_matrix<GBDFFRSource, DFFR_ANALYTIC_ROWS_PER_PASS>(
            info_out, inputs, stft_launch, params_all, noise_index_all, inds, param_eps, num_bin, nparams,
            num_derivs, start_freq_inds, table_space, table_bytes, nodes_used);
    else
        dffr_analytic_information_matrix<GBDFFRSource, DFFR_ANALYTIC_ROWS_PER_PASS_DOUBLE>(
            info_out, inputs, stft_launch, params_all, noise_index_all, inds, param_eps, num_bin, nparams,
            num_derivs, start_freq_inds, table_space, table_bytes, nodes_used);
}

size_t gb_dffr_analytic_table_bytes_wrap(
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft, int *inds, double *param_eps,
    int nparams, int num_derivs, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays, int rows_per_pass)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    if (gb_dffr_half_rows(rows_per_pass))
        return dffr_analytic_source_table_bytes<GBDFFRSource, DFFR_ANALYTIC_ROWS_PER_PASS>(
            inputs, inds, param_eps, nparams, num_derivs);
    return dffr_analytic_source_table_bytes<GBDFFRSource, DFFR_ANALYTIC_ROWS_PER_PASS_DOUBLE>(
        inputs, inds, param_eps, nparams, num_derivs);
}

void gb_dffr_fill_template_wrap(
    cmplx *template_out, int *start_out,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    dffr_fill_template<GBDFFRSource, DFFR_ROWS_PER_PASS>(template_out, start_out, inputs,
                                                         params_all, num_bin, nparams);
}

void gb_dffr_segment_table_wrap(
    double *effective_frequency, double *chirp_rate, cmplx *reference_phasor,
    cmplx *link_amplitude, cmplx *envelope_slope, cmplx *emission_phasor,
    double *emission_frequency, cmplx *tdi_weights, int *start_freq_ind,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays)
{
    STFTDomain *stft_launch = nullptr;
    const auto inputs = gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins,
                                       tdi_generation, linear_envelope, first_order_delays,
                                       &stft_launch);
    DFFRSegmentTableOutput output;
    output.effective_frequency = effective_frequency;
    output.chirp_rate = chirp_rate;
    output.reference_phasor = reference_phasor;
    output.link_amplitude = link_amplitude;
    output.envelope_slope = envelope_slope;
    output.emission_phasor = emission_phasor;
    output.emission_frequency = emission_frequency;
    output.tdi_weights = tdi_weights;
    output.start_freq_ind = start_freq_ind;
    dffr_segment_table<GBDFFRSource, DFFR_ROWS_PER_PASS>(output, inputs, params_all, num_bin,
                                                         nparams);
}

// ---- Time nodes: sizes and diagnostics (lat_dffr_chebyshev_nodes.hh) ----------------------------

void gb_dffr_time_nodes_sizes_wrap(
    int *num_panels, size_t *sums_per_source, size_t *arena_bytes, int *blocks_per_sm,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    int nparams, double t_ref, int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays, const GBDFFRTimeNodeCall &time_nodes)
{
    STFTDomain *stft_launch = nullptr;
    const auto node_inputs = gb_dffr_time_node_inputs(
        gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins, tdi_generation,
                       linear_envelope, first_order_delays, &stft_launch),
        time_nodes);
    *num_panels = node_inputs.nodes.num_panels;
    *sums_per_source = static_cast<size_t>(node_inputs.nodes.num_panels) *
                       dffr_time_nodes_sums_per_panel(node_inputs.nodes.num_nodes, node_inputs.band_capacity);
    DFFR_WINDOW_DISPATCH(node_inputs.dffr.settings.sampled_window,
        dffr_time_nodes_occupancy<GBDFFRTimeNodeTile<symmetric_window>>(node_inputs, arena_bytes,
                                                                         blocks_per_sm));
}

void gb_dffr_time_nodes_panels_wrap(
    int *node_start, int *node_width, int *uses_nodes, double *estimate,
    KinematicsTable *kinematics, STFTFresnel *fresnel, STFTDomain *stft,
    double *params_all, int num_bin, int nparams, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays, const GBDFFRTimeNodeCall &time_nodes)
{
    STFTDomain *stft_launch = nullptr;
    const auto node_inputs = gb_dffr_time_node_inputs(
        gb_dffr_inputs(kinematics, fresnel, stft, nparams, t_ref, n_side_bins, tdi_generation,
                       linear_envelope, first_order_delays, &stft_launch),
        time_nodes);
    DFFRTimeNodePanelOutput output{node_start, node_width, uses_nodes, estimate, nullptr};
    dffr_time_nodes_panels<GBDFFRSource, DFFR_TIME_NODES_ROWS_PER_PASS>(output, node_inputs, params_all,
                                                                        num_bin, nparams);
}

std::pair<int, int> gb_dffr_time_nodes_layout_wrap(
    int *panel_first_row, size_t panel_values, int *node_rows, double *weights, double *leading_weights,
    size_t node_values, int num_time_segments, double segment_duration, int degree, double max_panel_days)
{
    if (num_time_segments < 1 || panel_values < static_cast<size_t>(num_time_segments) + 1 ||
        node_values < static_cast<size_t>(num_time_segments) * LAT_CHEBYSHEV_MAX_NODES)
        throw std::invalid_argument("gb_dffr_time_nodes_layout: the arrays hold num_time_segments + 1 and "
                                    "num_time_segments * " + std::to_string(LAT_CHEBYSHEV_MAX_NODES) + " values.");
    // ? Tolerance and guard bins do not change the layout; any valid pair serves.
    const DFFRTimeNodes nodes =
        dffr_time_nodes(num_time_segments, segment_duration, degree, max_panel_days, 1.0, 0);
    const int num_nodes = nodes.num_nodes;
    const double leading_factor = lat_chebyshev_leading_factor(num_nodes);
    for (int panel = 0; panel <= nodes.num_panels; panel += 1)
        panel_first_row[panel] = lat_chebyshev_panel_start(nodes, panel);
    for (int panel = 0; panel < nodes.num_panels; panel += 1) {
        LatChebyshevPanel panel_nodes;
        lat_chebyshev_form_panel(nodes, panel, 0, 1, panel_nodes);
        for (int node = 0; node < num_nodes; node += 1) {
            node_rows[panel * num_nodes + node] = panel_nodes.points[node];
            leading_weights[panel * num_nodes + node] = panel_nodes.divided[node] * leading_factor;
        }
        // ? The kernels' order is [node][segment of the panel]; the diagnostic's [segment][node].
        std::vector<double> panel_weights(static_cast<size_t>(num_nodes) * panel_nodes.length);
        lat_chebyshev_barycentric(panel_nodes, num_nodes, panel_nodes.start, panel_nodes.length,
                                  panel_weights.data(), panel_nodes.length, 0, 1);
        for (int index = 0; index < panel_nodes.length; index += 1)
            for (int node = 0; node < num_nodes; node += 1)
                weights[(panel_nodes.start + index) * num_nodes + node] =
                    panel_weights[static_cast<size_t>(node) * panel_nodes.length + index];
    }
    return {nodes.num_panels, num_nodes};
}

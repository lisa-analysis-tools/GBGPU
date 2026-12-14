// GBGPU pybind11 module entry.
//
// Sibling of BBHx's binding_bbhx.cxx -- built fresh against the
// post-Phase-3L LAT setup (GBGPU had no prior pybind work to pull
// forward; BBHx's came from origin/pybind).

#include "binding_gbgpu.hpp"

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
#endif

// Single-registrant rule: this TU must not be marked as the wrapper owner.
// LAT's binding.cxx sets the toggle to 1; every downstream binding TU
// leaves it at 0 and asserts via this:
static_assert(!LISATOOLS_IS_WRAPPER_OWNER,
    "Single-registrant rule: only LISAanalysistools may register "
    "OrbitsWrap / TDIConfigWrap / LISAResponseWrap / WDM*/FD*/Spline* "
    "with pybind11. GBGPU's cgbgpu module is for GB-specific wrappers "
    "only (plus the GBTDIonTheFly + GBComputationGroup carve-out at "
    "Phase 3L.7). See plan it-is-time-to-delegated-peach.md "
    "and the existing pattern in "
    "lisa-on-gpu/src/fastlisaresponse/cutils/binding_tof.cxx.");

// ============================================================================
// Phase 3L.7g (2026-06-04): GBTDIonTheFlyWrap + GBComputationGroupWrap method
// bodies. Carved from lisa-on-gpu/src/fastlisaresponse/cutils/binding_tof.cxx
// (where they previously lived alongside the SOBBH equivalents). The free
// host wrappers they forward to -- gb_run_*_wrap, gb_fd_*_wrap,
// wdm_het_*_impl<GBTDIonTheFly>, gb_signal_het_*_wrap -- now live in
// gb_tdi_on_the_fly.cu (also in this cutils dir).
// ============================================================================

void GBTDIonTheFlyWrap::run_wave_tdi_wrap(
    array_type<std::complex<double>>tdi_channels_arr,
    array_type<double>tdi_amp, array_type<double>tdi_phase, array_type<double>phi_ref,
    array_type<double>params, array_type<double>t_arr, int N, int num_bin, int n_params, int nchannels
)
{
    gb_run_wave_tdi_wrap(
        waveform,
        (cmplx*)return_pointer_and_check_length(tdi_channels_arr, "tdi_channels_arr", N, num_bin * nchannels),
        return_pointer_and_check_length(tdi_amp, "tdi_amp", N, num_bin * nchannels),
        return_pointer_and_check_length(tdi_phase, "tdi_phase", N, num_bin * nchannels),
        return_pointer_and_check_length(phi_ref, "phi_ref", N, num_bin),
        return_pointer_and_check_length(params, "params", n_params, num_bin),
        return_pointer_and_check_length(t_arr, "t_arr", N, num_bin),
        N, num_bin, n_params, nchannels
    );
}

void GBTDIonTheFlyWrap::run_fd_wave_tdi_wrap(
    array_type<std::complex<double>> X_het,
    array_type<int>    k_f0_out,
    array_type<double> f0_grid_out,
    array_type<double> params,
    double t_start, double Tobs,
    int N_sparse, int num_bin, int n_params, int nchannels,
    double tukey_alpha
)
{
    gb_run_fd_wave_tdi_wrap(
        waveform,
        (cmplx*) return_pointer_and_check_length(X_het, "X_het",
                     N_sparse, num_bin * nchannels),
        return_pointer_and_check_length(k_f0_out, "k_f0_out", num_bin, 1),
        return_pointer_and_check_length(f0_grid_out, "f0_grid_out",
                     num_bin, 1),
        return_pointer_and_check_length(params, "params",
                     n_params, num_bin),
        t_start, Tobs,
        N_sparse, num_bin, n_params, nchannels,
        tukey_alpha
    );
}


// ---- FD analogs --------------------------------------------------

void GBComputationGroupWrap::gb_fd_fill_global(
    array_type<std::complex<double>> template_fill,
    OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    FDDomainWrap *fd_wrap,
    array_type<double> params_all, array_type<int> data_index_all,
    array_type<double> factors_all,
    array_type<int> template_start_inds,
    int num_bin, int nparams, double T, double t_start, double t_ref,
    int N_sparse, int nchannels, double tukey_alpha, double edge_frac)
{
    int n_rfft = fd_wrap->fd->n_rfft;
    // template_fill rows need not match fd->num_data: fill_global writes into
    // caller-provided template buffers (e.g. the Fisher's per-source dh
    // workspace), each row carrying its own window start
    // (template_start_inds, length = row count, indexed by data_index).
    if (template_fill.size() % ((size_t) n_rfft * nchannels) != 0 ||
        template_fill.size() == 0) {
        throw std::invalid_argument(
            "template_fill: length must be a positive multiple of "
            "n_rfft * nchannels.");
    }
    size_t num_rows = template_fill.size() / ((size_t) n_rfft * nchannels);
    gb_fd_fill_global_wrap(
        (cmplx*) return_pointer(template_fill, "template_fill"),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config, fd_wrap->fd,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(factors_all, "factors_all", num_bin, 1),
        return_pointer_and_check_length(template_start_inds,
            "template_start_inds", (int) num_rows, 1),
        num_bin, nparams, T, t_start, t_ref, N_sparse, nchannels, tukey_alpha, edge_frac);
}

void GBComputationGroupWrap::gb_fd_get_ll(
    array_type<double> d_h_out, array_type<double> h_h_out,
    OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    FDDomainWrap *fd_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double T, double t_start, double t_ref,
    int N_sparse, int nchannels, int tdi_type, double tukey_alpha, double edge_frac)
{
    gb_fd_get_ll_wrap(
        return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1),
        return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config, fd_wrap->fd,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, T, t_start, t_ref, N_sparse, nchannels, tdi_type, tukey_alpha, edge_frac);
}

void GBComputationGroupWrap::gb_fd_swap_ll(
    array_type<double> d_h_add_out, array_type<double> d_h_remove_out,
    array_type<double> add_add_out, array_type<double> remove_remove_out,
    array_type<double> add_remove_out,
    OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    FDDomainWrap *fd_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double T, double t_start, double t_ref,
    int N_sparse, int nchannels, int tdi_type, double tukey_alpha, double edge_frac)
{
    gb_fd_swap_ll_wrap(
        return_pointer_and_check_length(d_h_add_out, "d_h_add_out", num_bin, 1),
        return_pointer_and_check_length(d_h_remove_out, "d_h_remove_out", num_bin, 1),
        return_pointer_and_check_length(add_add_out, "add_add_out", num_bin, 1),
        return_pointer_and_check_length(remove_remove_out, "remove_remove_out", num_bin, 1),
        return_pointer_and_check_length(add_remove_out, "add_remove_out", num_bin, 1),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config, fd_wrap->fd,
        return_pointer_and_check_length(params_add_all, "params_add_all", nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, T, t_start, t_ref, N_sparse, nchannels, tdi_type, tukey_alpha, edge_frac);
}

void GBComputationGroupWrap::gb_fd_get_ll_grad(
    array_type<double> grad_out,
    OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    FDDomainWrap *fd_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps,
    int num_bin, int nparams, double T, double t_start, double t_ref,
    int N_sparse, int nchannels, int tdi_type)
{
    gb_fd_get_ll_grad_wrap(
        return_pointer_and_check_length(grad_out,        "grad_out",        nparams, num_bin),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config, fd_wrap->fd,
        return_pointer_and_check_length(params_all,      "params_all",      nparams, num_bin),
        return_pointer_and_check_length(data_index_all,  "data_index_all",  num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(param_eps,       "param_eps",       nparams, 1),
        num_bin, nparams, T, t_start, t_ref, N_sparse, nchannels, tdi_type);
}

void GBComputationGroupWrap::gb_fd_swap_ll_grad(
    array_type<double> grad_add_out, array_type<double> grad_remove_out,
    OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    FDDomainWrap *fd_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps_add, array_type<double> param_eps_remove,
    int num_bin, int nparams, double T, double t_start, double t_ref,
    int N_sparse, int nchannels, int tdi_type)
{
    gb_fd_swap_ll_grad_wrap(
        return_pointer_and_check_length(grad_add_out,      "grad_add_out",      nparams, num_bin),
        return_pointer_and_check_length(grad_remove_out,   "grad_remove_out",   nparams, num_bin),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config, fd_wrap->fd,
        return_pointer_and_check_length(params_add_all,    "params_add_all",    nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all,    "data_index_all",    num_bin, 1),
        return_pointer_and_check_length(noise_index_all,   "noise_index_all",   num_bin, 1),
        return_pointer_and_check_length(param_eps_add,     "param_eps_add",     nparams, 1),
        return_pointer_and_check_length(param_eps_remove,  "param_eps_remove",  nparams, 1),
        num_bin, nparams, T, t_start, t_ref, N_sparse, nchannels, tdi_type);
}


// ===========================================================================
// Chunked-heterodyne wrappers: thin pybind shims that unpack numpy arrays
// into raw pointers and forward to the C++ host wrappers in
// gb_tdi_on_the_fly.cu (the wraps themselves instantiate the templated
// wdm_het_*_impl<GBTDIonTheFly> from LAT's lat_chunked_het_kernels.hh).
// ===========================================================================

void GBComputationGroupWrap::gb_wdm_het_fill_global(
    array_type<double> template_fill,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    WDMSettingsWrap *wdm_settings_wrap,
    array_type<double> params_all, array_type<double> factors_all,
    array_type<int> data_index,
    array_type<double> chunk_t_starts,
    array_type<int> chunk_keep_lo, array_type<int> chunk_keep_hi,
    array_type<int> chunk_n_global_offset,
    array_type<double> wdm_window,
    int n_chunks, int num_bin, int nparams,
    int Nt_sub, int log2_Nt_sub,
    int N_sparse, int log2_N_sparse,
    int nchannels, int n_rfft_chunk,
    double T_chunk, double dt, double T, double t_ref,
    double tukey_alpha, int grid_dim, int N_cp_sig, int N_cp_orbit,
    int m_band_half_width, bool active_band)
{
    const int Nf = wdm_settings_wrap->wdm_settings->Nf;
    const int Nt = wdm_settings_wrap->wdm_settings->Nt;
    // active_band selects the template_fill layout: false -> dense parent grid
    // (nchannels, Nf, Nt); true -> active-band (nchannels, Nf_active, Nt_active),
    // mirroring WDMDomain so a settings-path AnalysisContainer buffer is
    // written/subtracted directly. per_template is one template slab; the
    // buffer holds num_templates such slabs and data_index[bin] routes each
    // binary into its own slab (0 -> offset 0, backward compatible).
    const size_t per_template = active_band
        ? (size_t) nchannels * wdm_settings_wrap->wdm_settings->Nf_active
                             * wdm_settings_wrap->wdm_settings->Nt_active
        : (size_t) nchannels * Nf * Nt;
    // The template_fill buffer length must be an integer multiple of one
    // template slab. Compute num_templates and check divisibility here (the
    // per-slab exact check below then confirms the length). data_index is
    // validated buffer-local (0..num_templates-1) so routing stays in-bounds.
    const size_t templ_total = template_fill.size();
    if (per_template == 0 || (templ_total % per_template) != 0) {
        throw std::invalid_argument(
            std::string("template_fill: length ") + std::to_string(templ_total)
            + " is not an integer multiple of one template slab ("
            + std::to_string(per_template) + ").");
    }
    const int num_templates = (int) (templ_total / per_template);
    gb_wdm_het_fill_global_wrap(
        return_pointer_and_check_length(template_fill, "template_fill",
                                        (int) per_template, num_templates),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        wdm_settings_wrap->wdm_settings,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(factors_all, "factors_all", num_bin, 1),
        return_pointer_and_check_length(data_index, "data_index", num_bin, 1),
        return_pointer_and_check_length(chunk_t_starts, "chunk_t_starts", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_lo, "chunk_keep_lo", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_hi, "chunk_keep_hi", n_chunks, 1),
        return_pointer_and_check_length(chunk_n_global_offset, "chunk_n_global_offset", n_chunks, 1),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt_sub, 1),
        n_chunks, num_bin, nparams,
        Nt_sub, log2_Nt_sub,
        N_sparse, log2_N_sparse,
        nchannels, n_rfft_chunk,
        T_chunk, dt, T, t_ref, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
        m_band_half_width, active_band);
}

void GBComputationGroupWrap::gb_wdm_het_get_ll(
    array_type<double> d_h_out, array_type<double> h_h_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    WDMSettingsWrap *wdm_settings_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> chunk_t_starts,
    array_type<int> chunk_keep_lo, array_type<int> chunk_keep_hi,
    array_type<int> chunk_n_global_offset,
    array_type<double> wdm_window,
    array_type<double> data_d, array_type<double> invC,
    int n_chunks, int num_bin, int nparams,
    int Nt_sub, int log2_Nt_sub,
    int N_sparse, int log2_N_sparse,
    int nchannels, int n_rfft_chunk,
    double T_chunk, double dt, double T, double t_ref, int tdi_type,
    double tukey_alpha, int grid_dim, int N_cp_sig, int N_cp_orbit,
    array_type<int> binary_perm, array_type<int> group_starts, array_type<int> group_ends,
    array_type<int> group_m_lo, array_type<int> group_m_hi, int n_groups,
    int m_band_half_width)
{
    const int gn = (n_groups > 0) ? n_groups : 1;
    const int Nf_active = wdm_settings_wrap->wdm_settings->Nf_active;
    const int Nt_active = wdm_settings_wrap->wdm_settings->Nt_active;
    gb_wdm_het_get_ll_wrap(
        return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1),
        return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        wdm_settings_wrap->wdm_settings,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(chunk_t_starts, "chunk_t_starts", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_lo, "chunk_keep_lo", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_hi, "chunk_keep_hi", n_chunks, 1),
        return_pointer_and_check_length(chunk_n_global_offset, "chunk_n_global_offset", n_chunks, 1),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt_sub, 1),
        // data_d / invC may hold ANY whole number of (walker, band) slabs --
        // the kernels stride into them via data_index / noise_index. Require
        // whole slabs only (per-slab strides below).
        (data_d.size() % ((size_t) nchannels * Nf_active * Nt_active) == 0
             && data_d.size() > 0
             ? return_pointer(data_d, "data_d")
             : throw std::invalid_argument(
                   "data_d: length must be a positive multiple of "
                   "nchannels * Nf_active * Nt_active.")),
        (invC.size() % ((tdi_type == TDI_XYZ)
                            ? (size_t) nchannels * nchannels * Nf_active * Nt_active
                            : (size_t) nchannels * Nf_active * Nt_active) == 0
             && invC.size() > 0
             ? return_pointer(invC, "invC")
             : throw std::invalid_argument(
                   "invC: length must be a positive multiple of the "
                   "per-slab inverse-covariance size.")),
        n_chunks, num_bin, nparams,
        Nt_sub, log2_Nt_sub,
        N_sparse, log2_N_sparse,
        nchannels, n_rfft_chunk,
        T_chunk, dt, T, t_ref, tdi_type, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
        return_pointer_and_check_length(binary_perm,  "binary_perm",  num_bin, 1),
        return_pointer_and_check_length(group_starts, "group_starts", gn, 1),
        return_pointer_and_check_length(group_ends,   "group_ends",   gn, 1),
        return_pointer_and_check_length(group_m_lo,   "group_m_lo",   gn, 1),
        return_pointer_and_check_length(group_m_hi,   "group_m_hi",   gn, 1),
        n_groups, m_band_half_width);
}

static int* stft_start_freq_pointer(array_type<int> start_freq_inds)
{
    return (start_freq_inds.size() == 0) ? nullptr : start_freq_inds.data();
}

// ---- STFT/Fresnel GB likelihood bindings (Stage 1) -------------------------
void GBComputationGroupWrap::gb_stft_get_ll(
    array_type<std::complex<double>> d_h_out, array_type<std::complex<double>> h_h_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    array_type<int> start_freq_inds)
{
    gb_stft_get_ll_wrap(
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1)),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_stft_get_fstat_ll(
    array_type<double> N_re_out, array_type<double> N_im_out,
    array_type<double> M_re_out, array_type<double> M_im_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    array_type<int> start_freq_inds)
{
    gb_stft_get_fstat_ll_wrap(
        return_pointer_and_check_length(N_re_out, "N_re_out", num_bin, 4),
        return_pointer_and_check_length(N_im_out, "N_im_out", num_bin, 4),
        return_pointer_and_check_length(M_re_out, "M_re_out", num_bin, 10),
        return_pointer_and_check_length(M_im_out, "M_im_out", num_bin, 10),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_stft_fill_global(
    array_type<std::complex<double>> template_fill,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all, array_type<int> data_index_all,
    array_type<double> factors_all,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase, bool active_band,
    array_type<int> start_freq_inds)
{
    gb_stft_fill_global_wrap(
        reinterpret_cast<cmplx*>(return_pointer_no_check(template_fill)),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(factors_all, "factors_all", num_bin, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase, active_band,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_stft_swap_ll(
    array_type<std::complex<double>> d_h_add_out, array_type<std::complex<double>> d_h_remove_out,
    array_type<std::complex<double>> add_add_out, array_type<std::complex<double>> remove_remove_out,
    array_type<std::complex<double>> add_remove_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    array_type<int> start_freq_inds)
{
    gb_stft_swap_ll_wrap(
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_add_out, "d_h_add_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_remove_out, "d_h_remove_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(add_add_out, "add_add_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(remove_remove_out, "remove_remove_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(add_remove_out, "add_remove_out", num_bin, 1)),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_add_all, "params_add_all", nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        stft_start_freq_pointer(start_freq_inds));
}

// ---- STFT/Fresnel GB gradient bindings (Stage 3) ---------------------------
void GBComputationGroupWrap::gb_stft_get_ll_grad(
    array_type<double> grad_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    array_type<int> start_freq_inds)
{
    gb_stft_get_ll_grad_wrap(
        return_pointer_and_check_length(grad_out, "grad_out", nparams, num_bin),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_stft_swap_ll_grad(
    array_type<double> grad_add_out, array_type<double> grad_remove_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps_add, array_type<double> param_eps_remove,
    int num_bin, int nparams, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    array_type<int> start_freq_inds)
{
    gb_stft_swap_ll_grad_wrap(
        return_pointer_and_check_length(grad_add_out,    "grad_add_out",    nparams, num_bin),
        return_pointer_and_check_length(grad_remove_out, "grad_remove_out", nparams, num_bin),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_add_all,    "params_add_all",    nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all,    "data_index_all",    num_bin, 1),
        return_pointer_and_check_length(noise_index_all,   "noise_index_all",   num_bin, 1),
        return_pointer_and_check_length(param_eps_add,     "param_eps_add",     nparams, 1),
        return_pointer_and_check_length(param_eps_remove,  "param_eps_remove",  nparams, 1),
        num_bin, nparams, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_stft_information_matrix(
    array_type<double> info_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all, array_type<int> noise_index_all,
    array_type<int> inds, array_type<double> param_eps,
    int num_bin, int nparams, int num_derivs, double T, double t_ref,
    int n_side_bins, double window_factor, bool freq_from_tdi_phase,
    bool easy_central_difference,
    array_type<int> start_freq_inds)
{
    gb_stft_information_matrix_wrap(
        return_pointer_and_check_length(info_out, "info_out", num_derivs * num_derivs, num_bin),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(inds, "inds", num_derivs, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, nparams, num_derivs, T, t_ref, n_side_bins, window_factor, freq_from_tdi_phase,
        easy_central_difference,
        stft_start_freq_pointer(start_freq_inds));
}

// ---- DFFR GB likelihood bindings (gb_dffr.hh) ------------------------------
// The time nodes of a call from its arguments: degree 0 runs the direct response, and the scratch of the node kernel
// may then be empty; gb_dffr.cu checks the scratch against the layout.
static GBDFFRTimeNodeCall gb_dffr_time_node_call(
    int degree, double max_panel_days, double tolerance, int guard_bins,
    array_type<std::complex<double>> node_sums, array_type<int> node_start, array_type<int> node_width,
    array_type<int> uses_nodes, array_type<double> estimate, int chunk)
{
    GBDFFRTimeNodeCall call{degree, max_panel_days, tolerance, guard_bins, nullptr, nullptr, nullptr, nullptr,
                            nullptr, chunk, 0, 0};
    if (degree <= 0)
        return call;
    call.node_sums = reinterpret_cast<cmplx*>(return_pointer_no_check(node_sums));
    call.node_start = return_pointer_no_check(node_start);
    call.node_width = return_pointer_no_check(node_width);
    call.uses_nodes = return_pointer_no_check(uses_nodes);
    call.estimate = return_pointer_no_check(estimate);
    call.node_sums_size = node_sums.size();
    const size_t sizes[3] = {node_width.size(), uses_nodes.size(), estimate.size()};
    call.panel_values = node_start.size();
    for (const size_t size : sizes)
        call.panel_values = (size < call.panel_values) ? size : call.panel_values;
    return call;
}

// The time nodes of a call without scratch: the Fisher matrix and the diagnostics.
static GBDFFRTimeNodeCall gb_dffr_time_node_settings(int degree, double max_panel_days, double tolerance,
                                                     int guard_bins)
{
    return GBDFFRTimeNodeCall{degree, max_panel_days, tolerance, guard_bins, nullptr, nullptr, nullptr, nullptr,
                              nullptr, 0, 0, 0};
}

void GBComputationGroupWrap::gb_dffr_get_ll(
    array_type<std::complex<double>> d_h_out, array_type<std::complex<double>> h_h_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    array_type<int> start_freq_inds, int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins,
    array_type<std::complex<double>> node_sums, array_type<int> node_start,
    array_type<int> node_width, array_type<int> uses_nodes, array_type<double> estimate, int chunk)
{
    gb_dffr_get_ll_wrap(
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1)),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        stft_start_freq_pointer(start_freq_inds),
        gb_dffr_time_node_call(time_node_degree, time_node_panel_days, time_node_tolerance,
                               time_node_guard_bins, node_sums, node_start, node_width, uses_nodes, estimate,
                               chunk));
}

void GBComputationGroupWrap::gb_dffr_fill_global(
    array_type<std::complex<double>> template_fill,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all, array_type<int> data_index_all,
    array_type<double> factors_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    array_type<int> start_freq_inds, int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins,
    array_type<std::complex<double>> node_sums, array_type<int> node_start,
    array_type<int> node_width, array_type<int> uses_nodes, array_type<double> estimate, int chunk)
{
    gb_dffr_fill_global_wrap(
        reinterpret_cast<cmplx*>(return_pointer_no_check(template_fill)),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(factors_all, "factors_all", num_bin, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        stft_start_freq_pointer(start_freq_inds),
        gb_dffr_time_node_call(time_node_degree, time_node_panel_days, time_node_tolerance,
                               time_node_guard_bins, node_sums, node_start, node_width, uses_nodes, estimate,
                               chunk));
}

void GBComputationGroupWrap::gb_dffr_swap_ll(
    array_type<std::complex<double>> d_h_add_out, array_type<std::complex<double>> d_h_remove_out,
    array_type<std::complex<double>> add_add_out, array_type<std::complex<double>> remove_remove_out,
    array_type<std::complex<double>> add_remove_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, array_type<int> start_freq_inds)
{
    gb_dffr_swap_ll_wrap(
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_add_out, "d_h_add_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(d_h_remove_out, "d_h_remove_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(add_add_out, "add_add_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(remove_remove_out, "remove_remove_out", num_bin, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(add_remove_out, "add_remove_out", num_bin, 1)),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_add_all, "params_add_all", nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        rows_per_pass, stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_dffr_get_fstat_ll(
    array_type<double> N_re_out, array_type<double> N_im_out,
    array_type<double> M_re_out, array_type<double> M_im_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, array_type<int> start_freq_inds)
{
    gb_dffr_get_fstat_ll_wrap(
        return_pointer_and_check_length(N_re_out, "N_re_out", num_bin, 4),
        return_pointer_and_check_length(N_im_out, "N_im_out", num_bin, 4),
        return_pointer_and_check_length(M_re_out, "M_re_out", num_bin, 10),
        return_pointer_and_check_length(M_im_out, "M_im_out", num_bin, 10),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        rows_per_pass, stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_dffr_get_fstat_terms(
    array_type<double> projections_out, array_type<double> overlaps_out,
    array_type<double> two_f_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, array_type<int> start_freq_inds, int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins,
    array_type<std::complex<double>> node_sums, array_type<int> node_start,
    array_type<int> node_width, array_type<int> uses_nodes, array_type<double> estimate, int chunk)
{
    gb_dffr_get_fstat_terms_wrap(
        return_pointer_and_check_length(projections_out, "projections_out", num_bin, 4),
        return_pointer_and_check_length(overlaps_out, "overlaps_out", num_bin, 10),
        return_pointer_and_check_length(two_f_out, "two_f_out", num_bin, 1),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        rows_per_pass, stft_start_freq_pointer(start_freq_inds),
        gb_dffr_time_node_call(time_node_degree, time_node_panel_days, time_node_tolerance,
                               time_node_guard_bins, node_sums, node_start, node_width, uses_nodes, estimate,
                               chunk));
}

void GBComputationGroupWrap::gb_dffr_get_ll_grad(
    array_type<double> grad_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    array_type<int> start_freq_inds)
{
    gb_dffr_get_ll_grad_wrap(
        return_pointer_and_check_length(grad_out, "grad_out", nparams, num_bin),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_dffr_swap_ll_grad(
    array_type<double> grad_add_out, array_type<double> grad_remove_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> param_eps_add, array_type<double> param_eps_remove,
    int num_bin, int nparams, double t_ref, int n_side_bins, int tdi_generation,
    bool linear_envelope, bool first_order_delays,
    int rows_per_pass, array_type<int> start_freq_inds)
{
    gb_dffr_swap_ll_grad_wrap(
        return_pointer_and_check_length(grad_add_out,    "grad_add_out",    nparams, num_bin),
        return_pointer_and_check_length(grad_remove_out, "grad_remove_out", nparams, num_bin),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_add_all,    "params_add_all",    nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all,    "data_index_all",    num_bin, 1),
        return_pointer_and_check_length(noise_index_all,   "noise_index_all",   num_bin, 1),
        return_pointer_and_check_length(param_eps_add,     "param_eps_add",     nparams, 1),
        return_pointer_and_check_length(param_eps_remove,  "param_eps_remove",  nparams, 1),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays,
        rows_per_pass, stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_dffr_information_matrix(
    array_type<double> info_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all, array_type<int> noise_index_all,
    array_type<int> inds, array_type<double> param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays,
    bool easy_central_difference, int rows_per_pass,
    array_type<int> start_freq_inds)
{
    gb_dffr_information_matrix_wrap(
        return_pointer_and_check_length(info_out, "info_out", num_derivs * num_derivs, num_bin),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(inds, "inds", num_derivs, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, nparams, num_derivs, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays, easy_central_difference,
        rows_per_pass, stft_start_freq_pointer(start_freq_inds));
}

void GBComputationGroupWrap::gb_dffr_analytic_information_matrix(
    array_type<double> info_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all, array_type<int> noise_index_all,
    array_type<int> inds, array_type<double> param_eps,
    int num_bin, int nparams, int num_derivs, double t_ref, int n_side_bins,
    int tdi_generation, bool linear_envelope, bool first_order_delays,
    int rows_per_pass, array_type<int> start_freq_inds, array_type<double> tables,
    int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins)
{
    gb_dffr_analytic_information_matrix_wrap(
        return_pointer_and_check_length(info_out, "info_out", num_derivs * num_derivs, num_bin),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(inds, "inds", num_derivs, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, nparams, num_derivs, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays, rows_per_pass,
        gb_dffr_time_node_settings(time_node_degree, time_node_panel_days, time_node_tolerance, time_node_guard_bins),
        stft_start_freq_pointer(start_freq_inds), return_pointer_no_check(tables), tables.size());
}

size_t GBComputationGroupWrap::gb_dffr_analytic_table_bytes(
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<int> inds, array_type<double> param_eps, int nparams, int num_derivs, double t_ref,
    int n_side_bins, int tdi_generation, bool linear_envelope, bool first_order_delays,
    int rows_per_pass)
{
    return gb_dffr_analytic_table_bytes_wrap(
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(inds, "inds", num_derivs, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        nparams, num_derivs, t_ref, n_side_bins, tdi_generation, linear_envelope, first_order_delays,
        rows_per_pass);
}

void GBComputationGroupWrap::gb_dffr_fill_template(
    array_type<std::complex<double>> template_out, array_type<int> start_out,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all, int num_bin, int nparams, double t_ref,
    int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays)
{
    const int num_times = fresnel_wrap->fresnel->num_times;
    gb_dffr_fill_template_wrap(
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            template_out, "template_out", num_bin * 3 * num_times, 2 * n_side_bins + 1)),
        return_pointer_and_check_length(start_out, "start_out", num_bin, num_times),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays);
}

void GBComputationGroupWrap::gb_dffr_segment_table(
    array_type<double> effective_frequency, array_type<double> chirp_rate,
    array_type<std::complex<double>> reference_phasor,
    array_type<std::complex<double>> link_amplitude,
    array_type<std::complex<double>> envelope_slope,
    array_type<std::complex<double>> emission_phasor,
    array_type<double> emission_frequency,
    array_type<std::complex<double>> tdi_weights, array_type<int> start_freq_ind,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap,
    STFTDomainWrap *stft_wrap,
    array_type<double> params_all, int num_bin, int nparams, double t_ref,
    int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays)
{
    const int segments = num_bin * fresnel_wrap->fresnel->num_times;
    gb_dffr_segment_table_wrap(
        return_pointer_and_check_length(effective_frequency, "effective_frequency", segments, 3),
        return_pointer_and_check_length(chirp_rate, "chirp_rate", segments, 3),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(reference_phasor, "reference_phasor", segments, 3)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(link_amplitude, "link_amplitude", segments, 6)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(envelope_slope, "envelope_slope", segments, 6)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(emission_phasor, "emission_phasor", segments, 6)),
        return_pointer_and_check_length(emission_frequency, "emission_frequency", segments, 6),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(tdi_weights, "tdi_weights", segments, 18)),
        return_pointer_and_check_length(start_freq_ind, "start_freq_ind", segments, 1),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays);
}

// ---- Time nodes of the DFFR response: sizes and diagnostics (gb_dffr.hh) -------------------------------
std::tuple<int, size_t, size_t, int> GBComputationGroupWrap::gb_dffr_time_nodes_sizes(
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    int nparams, double t_ref, int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays, int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins)
{
    int num_panels = 0, blocks_per_sm = 0;
    size_t sums_per_source = 0, arena_bytes = 0;
    gb_dffr_time_nodes_sizes_wrap(
        &num_panels, &sums_per_source, &arena_bytes, &blocks_per_sm,
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain, nparams, t_ref, n_side_bins,
        tdi_generation, linear_envelope, first_order_delays,
        gb_dffr_time_node_settings(time_node_degree, time_node_panel_days, time_node_tolerance, time_node_guard_bins));
    return {num_panels, sums_per_source, arena_bytes, blocks_per_sm};
}

void GBComputationGroupWrap::gb_dffr_time_nodes_panels(
    array_type<int> node_start, array_type<int> node_width, array_type<int> uses_nodes,
    array_type<double> estimate,
    KinematicsTableWrap *kinematics_wrap, STFTFresnelWrap *fresnel_wrap, STFTDomainWrap *stft_wrap,
    array_type<double> params_all, int num_bin, int nparams, double t_ref,
    int n_side_bins, int tdi_generation, bool linear_envelope,
    bool first_order_delays, int time_node_degree, double time_node_panel_days, double time_node_tolerance,
    int time_node_guard_bins)
{
    const GBDFFRTimeNodeCall call =
        gb_dffr_time_node_settings(time_node_degree, time_node_panel_days, time_node_tolerance, time_node_guard_bins);
    int num_panels = 0, blocks_per_sm = 0;
    size_t sums_per_source = 0, arena_bytes = 0;
    gb_dffr_time_nodes_sizes_wrap(&num_panels, &sums_per_source, &arena_bytes, &blocks_per_sm,
                                  &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain, nparams, t_ref,
                                  n_side_bins, tdi_generation, linear_envelope, first_order_delays, call);
    gb_dffr_time_nodes_panels_wrap(
        return_pointer_and_check_length(node_start, "node_start", num_bin, num_panels),
        return_pointer_and_check_length(node_width, "node_width", num_bin, num_panels),
        return_pointer_and_check_length(uses_nodes, "uses_nodes", num_bin, num_panels),
        return_pointer_and_check_length(estimate, "estimate", num_bin, num_panels),
        &kinematics_wrap->table, fresnel_wrap->fresnel, stft_wrap->domain,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        num_bin, nparams, t_ref, n_side_bins, tdi_generation,
        linear_envelope, first_order_delays, call);
}

std::pair<int, int> GBComputationGroupWrap::gb_dffr_time_nodes_layout(
    nb::ndarray<int, nb::device::cpu, nb::c_contig> panel_first_row,
    nb::ndarray<int, nb::device::cpu, nb::c_contig> node_rows,
    nb::ndarray<double, nb::device::cpu, nb::c_contig> weights,
    nb::ndarray<double, nb::device::cpu, nb::c_contig> leading_weights,
    int num_time_segments, double segment_duration, int degree, double max_panel_days)
{
    size_t node_values = node_rows.size();
    node_values = (weights.size() < node_values) ? weights.size() : node_values;
    node_values = (leading_weights.size() < node_values) ? leading_weights.size() : node_values;
    return gb_dffr_time_nodes_layout_wrap(panel_first_row.data(), panel_first_row.size(), node_rows.data(),
                                          weights.data(), leading_weights.data(), node_values, num_time_segments,
                                          segment_duration, degree, max_panel_days);
}

void GBComputationGroupWrap::gb_wdm_het_swap_ll(
    array_type<double> d_h_add_out, array_type<double> d_h_remove_out,
    array_type<double> add_add_out, array_type<double> remove_remove_out,
    array_type<double> add_remove_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    WDMSettingsWrap *wdm_settings_wrap,
    array_type<double> params_add_all, array_type<double> params_remove_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> chunk_t_starts,
    array_type<int> chunk_keep_lo, array_type<int> chunk_keep_hi,
    array_type<int> chunk_n_global_offset,
    array_type<double> wdm_window,
    array_type<double> data_d, array_type<double> invC,
    int n_chunks, int num_bin, int nparams,
    int Nt_sub, int log2_Nt_sub,
    int N_sparse, int log2_N_sparse,
    int nchannels, int n_rfft_chunk,
    double T_chunk, double dt, double T, double t_ref, int tdi_type,
    double tukey_alpha, int grid_dim, int N_cp_sig, int N_cp_orbit,
    array_type<int> binary_perm, array_type<int> group_starts, array_type<int> group_ends,
    array_type<int> group_m_lo, array_type<int> group_m_hi, int n_groups,
    array_type<int> pair_m_lo_b, array_type<int> pair_m_hi_b,
    int m_band_half_width)
{
    const int gn = (n_groups > 0) ? n_groups : 1;
    const int Nf_active = wdm_settings_wrap->wdm_settings->Nf_active;
    const int Nt_active = wdm_settings_wrap->wdm_settings->Nt_active;
    gb_wdm_het_swap_ll_wrap(
        return_pointer_and_check_length(d_h_add_out,       "d_h_add_out",       num_bin, 1),
        return_pointer_and_check_length(d_h_remove_out,    "d_h_remove_out",    num_bin, 1),
        return_pointer_and_check_length(add_add_out,       "add_add_out",       num_bin, 1),
        return_pointer_and_check_length(remove_remove_out, "remove_remove_out", num_bin, 1),
        return_pointer_and_check_length(add_remove_out,    "add_remove_out",    num_bin, 1),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        wdm_settings_wrap->wdm_settings,
        return_pointer_and_check_length(params_add_all,    "params_add_all",    nparams, num_bin),
        return_pointer_and_check_length(params_remove_all, "params_remove_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all,    "data_index_all",    num_bin, 1),
        return_pointer_and_check_length(noise_index_all,   "noise_index_all",   num_bin, 1),
        return_pointer_and_check_length(chunk_t_starts,    "chunk_t_starts",    n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_lo,     "chunk_keep_lo",     n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_hi,     "chunk_keep_hi",     n_chunks, 1),
        return_pointer_and_check_length(chunk_n_global_offset, "chunk_n_global_offset", n_chunks, 1),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt_sub, 1),
        // data_d / invC may hold ANY whole number of (walker, band) slabs --
        // the kernels stride into them via data_index / noise_index. Require
        // whole slabs only (per-slab strides below).
        (data_d.size() % ((size_t) nchannels * Nf_active * Nt_active) == 0
             && data_d.size() > 0
             ? return_pointer(data_d, "data_d")
             : throw std::invalid_argument(
                   "data_d: length must be a positive multiple of "
                   "nchannels * Nf_active * Nt_active.")),
        (invC.size() % ((tdi_type == TDI_XYZ)
                            ? (size_t) nchannels * nchannels * Nf_active * Nt_active
                            : (size_t) nchannels * Nf_active * Nt_active) == 0
             && invC.size() > 0
             ? return_pointer(invC, "invC")
             : throw std::invalid_argument(
                   "invC: length must be a positive multiple of the "
                   "per-slab inverse-covariance size.")),
        n_chunks, num_bin, nparams,
        Nt_sub, log2_Nt_sub,
        N_sparse, log2_N_sparse,
        nchannels, n_rfft_chunk,
        T_chunk, dt, T, t_ref, tdi_type, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
        return_pointer_and_check_length(binary_perm,  "binary_perm",  num_bin, 1),
        return_pointer_and_check_length(group_starts, "group_starts", gn, 1),
        return_pointer_and_check_length(group_ends,   "group_ends",   gn, 1),
        return_pointer_and_check_length(group_m_lo,   "group_m_lo",   gn, 1),
        return_pointer_and_check_length(group_m_hi,   "group_m_hi",   gn, 1),
        n_groups,
        return_pointer_and_check_length(pair_m_lo_b, "pair_m_lo_b", num_bin, 1),
        return_pointer_and_check_length(pair_m_hi_b, "pair_m_hi_b", num_bin, 1),
        m_band_half_width);
}

void GBComputationGroupWrap::gb_wdm_het_get_fstat_ll(
    array_type<double> N_arr_re_out, array_type<double> N_arr_im_out,
    array_type<double> M_mat_re_out, array_type<double> M_mat_im_out,
    OrbitsWrap *orbits_wrap, TDIConfigWrap *tdi_config_wrap,
    WDMSettingsWrap *wdm_settings_wrap,
    array_type<double> params_all,
    array_type<int> data_index_all, array_type<int> noise_index_all,
    array_type<double> chunk_t_starts,
    array_type<int> chunk_keep_lo, array_type<int> chunk_keep_hi,
    array_type<int> chunk_n_global_offset,
    array_type<double> wdm_window,
    array_type<double> data_d, array_type<double> invC,
    int n_chunks, int num_bin, int nparams,
    int Nt_sub, int log2_Nt_sub,
    int N_sparse, int log2_N_sparse,
    int nchannels, int n_rfft_chunk,
    double T_chunk, double dt, double T, double t_ref, int tdi_type,
    double tukey_alpha, int grid_dim, int m_band_half_width)
{
    const int Nf_active = wdm_settings_wrap->wdm_settings->Nf_active;
    const int Nt_active = wdm_settings_wrap->wdm_settings->Nt_active;
    gb_wdm_het_get_fstat_ll_wrap(
        return_pointer_and_check_length(N_arr_re_out, "N_arr_re_out", num_bin, 4),
        return_pointer_and_check_length(N_arr_im_out, "N_arr_im_out", num_bin, 4),
        return_pointer_and_check_length(M_mat_re_out, "M_mat_re_out", num_bin, 10),
        return_pointer_and_check_length(M_mat_im_out, "M_mat_im_out", num_bin, 10),
        orbits_wrap->orbits, tdi_config_wrap->tdi_config,
        wdm_settings_wrap->wdm_settings,
        return_pointer_and_check_length(params_all, "params_all", nparams, num_bin),
        return_pointer_and_check_length(data_index_all, "data_index_all", num_bin, 1),
        return_pointer_and_check_length(noise_index_all, "noise_index_all", num_bin, 1),
        return_pointer_and_check_length(chunk_t_starts, "chunk_t_starts", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_lo, "chunk_keep_lo", n_chunks, 1),
        return_pointer_and_check_length(chunk_keep_hi, "chunk_keep_hi", n_chunks, 1),
        return_pointer_and_check_length(chunk_n_global_offset, "chunk_n_global_offset", n_chunks, 1),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt_sub, 1),
        // data_d / invC may hold ANY whole number of (walker, band) slabs --
        // the kernels stride into them via data_index / noise_index. Require
        // whole slabs only (per-slab strides below).
        (data_d.size() % ((size_t) nchannels * Nf_active * Nt_active) == 0
             && data_d.size() > 0
             ? return_pointer(data_d, "data_d")
             : throw std::invalid_argument(
                   "data_d: length must be a positive multiple of "
                   "nchannels * Nf_active * Nt_active.")),
        (invC.size() % ((tdi_type == TDI_XYZ)
                            ? (size_t) nchannels * nchannels * Nf_active * Nt_active
                            : (size_t) nchannels * Nf_active * Nt_active) == 0
             && invC.size() > 0
             ? return_pointer(invC, "invC")
             : throw std::invalid_argument(
                   "invC: length must be a positive multiple of the "
                   "per-slab inverse-covariance size.")),
        n_chunks, num_bin, nparams,
        Nt_sub, log2_Nt_sub,
        N_sparse, log2_N_sparse,
        nchannels, n_rfft_chunk,
        T_chunk, dt, T, t_ref, tdi_type,
        tukey_alpha, grid_dim, m_band_half_width);
}


// ---- Signal-heterodyne (v2 polyphase) pybind shims ------------------------

void GBComputationGroupWrap::gb_signal_het_get_ll(
    array_type<double> d_h_out, array_type<double> h_h_out,
    array_type<std::complex<double>> fd_rfft_all,
    array_type<std::complex<double>> c0_sparse_all,
    array_type<std::complex<double>> A0_all,
    array_type<std::complex<double>> A1_all,
    array_type<std::complex<double>> B0_all,
    array_type<std::complex<double>> B1_all,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_cand_all,
    array_type<double> params_ref_all,
    array_type<int> data_index_all,
    int num_bin, int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    int m_active_half_width,
    double layer_df, double dt,
    int nchannels, int tdi_type,
    int n_rfft, double max_r)
{
    (void) Nt_layer;
    const size_t b_xyz = (size_t) num_data * nchannels * nchannels
                       * Nf_active * N_sparse_t;
    const size_t b_diag = (size_t) num_data * nchannels * Nf_active * N_sparse_t;
    gb_signal_het_get_ll_wrap(
        return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1),
        return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            fd_rfft_all, "fd_rfft_all",
            (size_t) num_bin * nchannels * n_rfft, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_all, "c0_sparse_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A0_all, "A0_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A1_all, "A1_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B0_all, "B0_all",
            (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B1_all, "B1_all",
            (tdi_type == 0) ? b_xyz : b_diag, 1)),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_cand_all, "params_cand_all",
                                         nparams, num_bin),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        return_pointer_and_check_length(data_index_all, "data_index_all",
                                         num_bin, 1),
        num_bin, num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        m_active_half_width,
        layer_df, dt,
        nchannels, tdi_type,
        n_rfft, max_r);
}

void GBComputationGroupWrap::gb_signal_het_get_ll_sparse(
    array_type<double> d_h_out, array_type<double> h_h_out,
    array_type<std::complex<double>> X_het_all,
    array_type<int> k_f0_all,
    array_type<std::complex<double>> c0_sparse_all,
    array_type<std::complex<double>> A0_all,
    array_type<std::complex<double>> A1_all,
    array_type<std::complex<double>> B0_all,
    array_type<std::complex<double>> B1_all,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_cand_all,
    array_type<double> params_ref_all,
    array_type<int> data_index_all,
    int num_bin, int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    int m_active_half_width,
    double layer_df, double dt,
    int nchannels, int tdi_type,
    int N_sparse_fd, double max_r)
{
    (void) Nt_layer;
    const size_t b_xyz = (size_t) num_data * nchannels * nchannels
                       * Nf_active * N_sparse_t;
    const size_t b_diag = (size_t) num_data * nchannels * Nf_active * N_sparse_t;
    gb_signal_het_get_ll_sparse_wrap(
        return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1),
        return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            X_het_all, "X_het_all",
            (size_t) num_bin * nchannels * N_sparse_fd, 1)),
        return_pointer_and_check_length(k_f0_all, "k_f0_all", num_bin, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_all, "c0_sparse_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A0_all, "A0_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A1_all, "A1_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B0_all, "B0_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B1_all, "B1_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        nullptr, nullptr,   /* B0nc/B1nc: this validation path stays complex */
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_cand_all, "params_cand_all",
                                         nparams, num_bin),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        return_pointer_and_check_length(data_index_all, "data_index_all",
                                         num_bin, 1),
        num_bin, num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        m_active_half_width,
        layer_df, dt,
        nchannels, tdi_type,
        N_sparse_fd, max_r, 0);
}

void GBComputationGroupWrap::gb_signal_het_get_ll_in_kernel(
    GBTDIonTheFlyWrap *tdi_wrap,
    array_type<double> d_h_out, array_type<double> h_h_out,
    array_type<std::complex<double>> c0_sparse_all,
    array_type<std::complex<double>> A0_all,
    array_type<std::complex<double>> A1_all,
    array_type<std::complex<double>> B0_all,
    array_type<std::complex<double>> B1_all,
    array_type<std::complex<double>> B0nc_all,
    array_type<std::complex<double>> B1nc_all,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_cand_all,
    array_type<double> params_ref_all,
    array_type<int> data_index_all,
    int num_bin, int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    int m_active_half_width,
    double layer_df, double dt,
    double T_obs, double t_start,
    int nchannels, int tdi_type,
    int N_sparse_fd, double tukey_alpha, double max_r, int project_real)
{
    (void) Nt_layer;
    const size_t b_xyz  = (size_t) num_data * nchannels * nchannels
                        * Nf_active * N_sparse_t;
    const size_t b_diag = (size_t) num_data * nchannels * Nf_active * N_sparse_t;

    gb_signal_het_get_ll_in_kernel_wrap(
        tdi_wrap->waveform,
        return_pointer_and_check_length(d_h_out, "d_h_out", num_bin, 1),
        return_pointer_and_check_length(h_h_out, "h_h_out", num_bin, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_all, "c0_sparse_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A0_all, "A0_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A1_all, "A1_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B0_all, "B0_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B1_all, "B1_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B0nc_all, "B0nc_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B1nc_all, "B1nc_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_cand_all, "params_cand_all",
                                         nparams, num_bin),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        return_pointer_and_check_length(data_index_all, "data_index_all",
                                         num_bin, 1),
        num_bin, num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        m_active_half_width,
        layer_df, dt,
        T_obs, t_start,
        nchannels, tdi_type,
        N_sparse_fd, tukey_alpha, max_r, project_real);
}

void GBComputationGroupWrap::gb_signal_het_fill_global_in_kernel(
    GBTDIonTheFlyWrap *tdi_wrap,
    array_type<double> template_fill,
    array_type<std::complex<double>> c0_sparse_all,
    array_type<std::complex<double>> c0_dense_complex_all,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_cand_all,
    array_type<double> params_ref_all,
    array_type<double> factors_all,
    array_type<int> data_index_all,
    int num_bin, int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    int m_active_half_width,
    double layer_df, double dt,
    double T_obs, double t_start,
    int nchannels,
    int N_sparse_fd, double tukey_alpha, double max_r)
{
    (void) Nt_layer;
    gb_signal_het_fill_global_in_kernel_wrap(
        tdi_wrap->waveform,
        return_pointer_and_check_length(template_fill, "template_fill",
            (size_t) num_data * nchannels * Nf * Nt, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_all, "c0_sparse_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_dense_complex_all, "c0_dense_complex_all",
            (size_t) num_data * nchannels * Nf_active * Nt_active, 1)),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_cand_all, "params_cand_all",
                                         nparams, num_bin),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        return_pointer_and_check_length(factors_all, "factors_all",
                                         num_bin, 1),
        return_pointer_and_check_length(data_index_all, "data_index_all",
                                         num_bin, 1),
        num_bin, num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        m_active_half_width,
        layer_df, dt,
        T_obs, t_start,
        nchannels,
        N_sparse_fd, tukey_alpha, max_r);
}

void GBComputationGroupWrap::gb_signal_het_make_reference(
    GBTDIonTheFlyWrap *tdi_wrap,
    array_type<std::complex<double>> c0_sparse_out,
    array_type<std::complex<double>> c0_dense_out,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_ref_all,
    int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    double layer_df, double dt,
    double T_obs, double t_start,
    int nchannels,
    int N_sparse_fd, double tukey_alpha)
{
    gb_signal_het_make_reference_wrap(
        tdi_wrap->waveform,
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_out, "c0_sparse_out",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_dense_out, "c0_dense_out",
            (size_t) num_data * nchannels * Nf_active * Nt_active, 1)),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        layer_df, dt,
        T_obs, t_start,
        nchannels,
        N_sparse_fd, tukey_alpha);
}

void GBComputationGroupWrap::gb_signal_het_get_ll_grad_in_kernel(
    GBTDIonTheFlyWrap *tdi_wrap,
    array_type<double> grad_out,
    array_type<double> d_h_central, array_type<double> h_h_central,
    array_type<std::complex<double>> c0_sparse_all,
    array_type<std::complex<double>> A0_all,
    array_type<std::complex<double>> A1_all,
    array_type<std::complex<double>> B0_all,
    array_type<std::complex<double>> B1_all,
    array_type<double> wdm_window,
    array_type<int> n_sparse_local_arr,
    array_type<double> params_cand_all,
    array_type<double> params_ref_all,
    array_type<int> data_index_all,
    array_type<double> param_eps,
    int num_bin, int num_data,
    int nparams, int f0_idx, int fdot_idx,
    int Nf, int Nt, int Nf_active, int Nt_active,
    int Nt_layer, int N_sparse_t, int stride,
    int ind_min_t, int ind_min_f,
    int m_active_half_width,
    double layer_df, double dt,
    double T_obs, double t_start,
    int nchannels, int tdi_type,
    int N_sparse_fd, double tukey_alpha, double max_r)
{
    (void) Nt_layer;
    const size_t b_xyz  = (size_t) num_data * nchannels * nchannels
                        * Nf_active * N_sparse_t;
    const size_t b_diag = (size_t) num_data * nchannels * Nf_active * N_sparse_t;

    gb_signal_het_get_ll_grad_in_kernel_wrap(
        tdi_wrap->waveform,
        return_pointer_and_check_length(grad_out, "grad_out",
                                         nparams, num_bin),
        return_pointer_and_check_length(d_h_central, "d_h_central", num_bin, 1),
        return_pointer_and_check_length(h_h_central, "h_h_central", num_bin, 1),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            c0_sparse_all, "c0_sparse_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A0_all, "A0_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            A1_all, "A1_all",
            (size_t) num_data * nchannels * Nf_active * N_sparse_t, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B0_all, "B0_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        reinterpret_cast<cmplx*>(return_pointer_and_check_length(
            B1_all, "B1_all", (tdi_type == 0) ? b_xyz : b_diag, 1)),
        return_pointer_and_check_length(wdm_window, "wdm_window", Nt, 1),
        return_pointer_and_check_length(n_sparse_local_arr, "n_sparse_local",
                                         N_sparse_t, 1),
        return_pointer_and_check_length(params_cand_all, "params_cand_all",
                                         nparams, num_bin),
        return_pointer_and_check_length(params_ref_all, "params_ref_all",
                                         nparams, num_data),
        return_pointer_and_check_length(data_index_all, "data_index_all",
                                         num_bin, 1),
        return_pointer_and_check_length(param_eps, "param_eps", nparams, 1),
        num_bin, num_data,
        nparams, f0_idx, fdot_idx,
        Nf, Nt, Nf_active, Nt_active,
        Nt_layer, N_sparse_t, stride,
        ind_min_t, ind_min_f,
        m_active_half_width,
        layer_df, dt,
        T_obs, t_start,
        nchannels, tdi_type,
        N_sparse_fd, tukey_alpha, max_r);
}


void gbgpu_part(nb::module_ &m) {
#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<GBGPUComputationWrap>(m, "GBGPUComputationWrapGPU")
#else
    nb::class_<GBGPUComputationWrap>(m, "GBGPUComputationWrapCPU")
#endif
        .def(nb::init<>())
        // gbgpu_utils.hh (migrated from gbgpu_utils_wrap.pyx)
        .def("get_ll", &GBGPUComputationWrap::get_ll,
             "Compute <d|h> and <h|h> per-binary.")
        .def("fill_global", &GBGPUComputationWrap::fill_global,
             "Sum per-binary templates into global A/E data buffers.")
        .def("swap_ll_diff", &GBGPUComputationWrap::swap_ll_diff,
             "Swap-likelihood per-binary differences.")
        // SharedMemoryGBGPU.hpp (migrated from sharedmemgbgpu.pyx)
        .def("SharedMemoryWaveComp_wrap",
             &GBGPUComputationWrap::SharedMemoryWaveComp_wrap,
             "Shared-memory GB waveform generation.")
        .def("SharedMemoryLikeComp_wrap",
             &GBGPUComputationWrap::SharedMemoryLikeComp_wrap,
             "Shared-memory GB likelihood evaluation.")
        .def("SharedMemorySwapLikeComp_wrap",
             &GBGPUComputationWrap::SharedMemorySwapLikeComp_wrap,
             "Shared-memory GB swap-likelihood evaluation.")
        .def("SharedMemoryChiSquaredComp_wrap",
             &GBGPUComputationWrap::SharedMemoryChiSquaredComp_wrap,
             "Shared-memory GB chi-squared evaluation.")
        .def("SharedMemoryGenerateGlobal_wrap",
             &GBGPUComputationWrap::SharedMemoryGenerateGlobal_wrap,
             "Shared-memory GB global-template generation.")
        .def("SharedMemoryFstatLikeComp_wrap",
             &GBGPUComputationWrap::SharedMemoryFstatLikeComp_wrap,
             "Shared-memory GB F-statistic likelihood evaluation.")
        .def("SharedMemoryInfoMatComp_wrap",
             &GBGPUComputationWrap::SharedMemoryInfoMatComp_wrap,
             "Shared-memory GB Fisher/information-matrix evaluation (mojito).")
        ;

    // ========================================================================
    // Phase 3L.7g (2026-06-04): GBTDIonTheFlyWrap + GBComputationGroupWrap
    // pybind11 registrations. Carved out of lisa-on-gpu's binding_tof.cxx.
    // The SOBBH equivalents stay in lisa-on-gpu until Phase 3L.8 lands them in
    // BBHx.
    // ========================================================================

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<GBTDIonTheFlyWrap>(m, "GBTDIonTheFlyWrapGPU")
#else
    nb::class_<GBTDIonTheFlyWrap>(m, "GBTDIonTheFlyWrapCPU")
#endif
    .def(nb::init<OrbitsWrap *, TDIConfigWrap *, double, double>(),
         nb::arg("orbits"), nb::arg("tdi_config"), nb::arg("Tobs"), nb::arg("t_ref"))
    .def("run_wave_tdi_wrap", &GBTDIonTheFlyWrap::run_wave_tdi_wrap, "Preform TDI combinations.")
    .def("run_fd_wave_tdi_wrap", &GBTDIonTheFlyWrap::run_fd_wave_tdi_wrap,
         "Heterodyne FD GB TDI on a sparse time grid. tukey_alpha applies a "
         "scipy.signal.windows.tukey(N_sparse, alpha) taper to the slow "
         "signal before the in-place FFT; pass the same alpha used on the "
         "dense rfft(Tukey*td) side so the two FD paths agree.",
         nb::arg("X_het"), nb::arg("k_f0_out"), nb::arg("f0_grid_out"),
         nb::arg("params"), nb::arg("t_start"), nb::arg("Tobs"),
         nb::arg("N_sparse"), nb::arg("num_bin"), nb::arg("n_params"),
         nb::arg("nchannels"), nb::arg("tukey_alpha") = 0.0)
    .def("get_buffer_size", &GBTDIonTheFlyWrap::get_buffer_size, "Get needed buffer size.")
    .def("get_fd_buffer_size", &GBTDIonTheFlyWrap::get_fd_buffer_size,
         "Get shared-memory size for the heterodyne FD kernel.")
    .def_rw("orbits", &GBTDIonTheFlyWrap::orbits)
    .def_rw("tdi_config", &GBTDIonTheFlyWrap::tdi_config)
    ;

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<GBTDIonTheFly>(m, "GBTDIonTheFlyGPU")
#else
    nb::class_<GBTDIonTheFly>(m, "GBTDIonTheFlyCPU")
#endif
    .def(nb::init<Orbits *, TDIConfig*, double, double>(),
         nb::arg("orbits"), nb::arg("tdi_config"), nb::arg("Tobs"), nb::arg("t_ref"))
    ;

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
    nb::class_<GBComputationGroupWrap>(m, "GBComputationGroupWrapGPU")
#else
    nb::class_<GBComputationGroupWrap>(m, "GBComputationGroupWrapCPU")
#endif
    .def(nb::init<>())
    .def("gb_fd_fill_global", &GBComputationGroupWrap::gb_fd_fill_global,
         "FD analog of gb_wdm_fill_global: scatter per-source heterodyne FD onto a "
         "global rfft-grid template (cmplx, shape (num_data, nchannels, n_rfft)).")
    .def("gb_fd_get_ll", &GBComputationGroupWrap::gb_fd_get_ll,
         "FD analog of gb_wdm_get_ll: (d|h) and (h|h) per binary using the "
         "lisatools FD inner product (4 Re sum conj(d) h invC * df).  tdi_type "
         "selects between TDI_XYZ (cross-channel 3x3 invC) and TDI_AET/TDI_AE "
         "(diagonal invC).")
    .def("gb_fd_swap_ll", &GBComputationGroupWrap::gb_fd_swap_ll,
         "FD analog of gb_wdm_swap_ll: returns the five inner products "
         "<d|h_add>, <d|h_remove>, <h_add|h_add>, <h_remove|h_remove>, "
         "<h_add|h_remove> needed for an RJMCMC swap proposal.")
    .def("gb_fd_get_ll_grad", &GBComputationGroupWrap::gb_fd_get_ll_grad,
         "FD analog of gb_wdm_get_ll_grad: chain-rule parameter gradient of "
         "L = -1/2 <d-h|d-h> evaluated in the sparse-FD heterodyne pipeline. "
         "param_eps[k] is the central-FD step for theta_k (pass <= 0 to "
         "freeze).")
    .def("gb_fd_swap_ll_grad", &GBComputationGroupWrap::gb_fd_swap_ll_grad,
         "FD analog of gb_wdm_swap_ll_grad: returns (grad_add, grad_remove), "
         "the per-binary derivatives of ll_diff = L(after swap) - L(before "
         "swap) with respect to theta_add and theta_remove respectively.")
    .def("gb_wdm_het_fill_global", &GBComputationGroupWrap::gb_wdm_het_fill_global,
         "Chunked-heterodyne fill_global. Builds the WDM-domain GB template by "
         "iterating over precomputed chunks (chunk_t_starts / keep_lo / keep_hi / "
         "n_global_offset). Each block (chunk) walks all binaries so per-chunk "
         "PSD/data slabs are reused. grid_dim picks the launch grid (use "
         "chunked_het_grid_dim).")
    .def("gb_wdm_het_get_ll", &GBComputationGroupWrap::gb_wdm_het_get_ll,
         "Chunked-heterodyne get_ll. Returns <d|h> and <h|h> per binary, "
         "matching gb_wdm_get_ll up to numerical precision.")
    .def("gb_wdm_het_swap_ll", &GBComputationGroupWrap::gb_wdm_het_swap_ll,
         "Chunked-heterodyne swap_ll. Returns the same five inner products as "
         "gb_wdm_swap_ll: <d|h_add>, <d|h_remove>, <h_add|h_add>, "
         "<h_remove|h_remove>, <h_add|h_remove>.")
    .def("gb_wdm_het_get_fstat_ll", &GBComputationGroupWrap::gb_wdm_het_get_fstat_ll,
         "Chunked-heterodyne F-stat. Returns per-binary N_arr (4,) = "
         "<d|A_i> and M_mat (10,) = <A_i|A_j> upper-triangle (4 basis "
         "filters per Cornish & Crowder '05). Python computes "
         "F = N^T M^{-1} N / 2 from these. Imag outputs always 0 "
         "(WDM coefficients are real).")
    .def("gb_signal_het_get_ll", &GBComputationGroupWrap::gb_signal_het_get_ll,
         "Signal-heterodyne (v2 polyphase) get_ll. Takes precomputed "
         "rfft(Tukey*td) per binary plus reference c0_sparse/A0/A1/B0/B1; "
         "returns per-binary <d|h>, <h|h> via the bin-folded inner-product "
         "accumulator. Stage 1: CPU only, FD as input. Stage 2 will move FD "
         "generation in-kernel via a sparse-spline absolute-FD source.")
    .def("gb_signal_het_get_ll_sparse", &GBComputationGroupWrap::gb_signal_het_get_ll_sparse,
         "Stage 2a sparse-FD signal-het get_ll. Consumes X_het (length "
         "N_sparse_fd per binary per channel) + per-binary k_f0. Polyphase "
         "fold iterates only the N_sparse_fd nonzero bins. Stage 2b will fill "
         "X_het in-kernel from the source-class heterodyned sparse rfft.")
    .def("gb_signal_het_get_ll_in_kernel", &GBComputationGroupWrap::gb_signal_het_get_ll_in_kernel,
         "Stage 2b in-kernel sparse-FD signal-het get_ll. Fuses "
         "gb_run_fd_wave_tdi (sparse heterodyned rfft from the GB source "
         "class) with the polyphase + bin-fold pipeline. Takes a "
         "GBTDIonTheFlyWrap; X_het is held in a transient per-call buffer. "
         "tukey_alpha must be supplied by the caller and match the alpha "
         "used to window the dense rfft(Tukey*td) on the analysis side -- "
         "NO default is provided so the C++ and Python sides cannot fall "
         "out of sync. max_r > 0 caps |r| per channel-cell to prevent "
         "the positive-logL blowup at angle excursions; max_r <= 0 "
         "disables the clip (preserves pre-fix behavior).")
    .def("gb_signal_het_fill_global_in_kernel",
         &GBComputationGroupWrap::gb_signal_het_fill_global_in_kernel,
         "Signal-het fill_global. Same FD + polyphase + r_sparse path as "
         "get_ll_in_kernel, but reconstructs the dense candidate template "
         "via r_dense = interp(r_sparse * e^{-i phi_pred}) * e^{+i phi_pred}, "
         "multiplies by stored c0_dense_complex on the active band, takes "
         "the real part, and scatters factor * Re(c1_dense) into "
         "template_fill at the absolute (m, n_global) WDM positions. "
         "Caller pre-zeroes / accumulates into template_fill. tukey_alpha "
         "must be supplied by the caller (no default).")
    .def("gb_signal_het_make_reference",
         &GBComputationGroupWrap::gb_signal_het_make_reference,
         "Reference producer: run gb_run_fd_wave_tdi on the REFERENCE params + "
         "the same polyphase as get_ll over ALL Nf_active layers, emitting the "
         "complex WDM c0 at the sparse grid (c0_sparse_out) and full Nt "
         "resolution (c0_dense_out). Replaces the Python polyphase so the sig-het "
         "reference comes from the backend. CPU-only (GPU TODO).")
    .def("gb_signal_het_get_ll_grad_in_kernel",
         &GBComputationGroupWrap::gb_signal_het_get_ll_grad_in_kernel,
         "Signal-het central-difference gradient of logL = d_h - 0.5*h_h. "
         "param_eps[k] is the per-parameter finite-difference step; "
         "eps_k <= 0 freezes dimension k. Returns grad[num_bin, nparams] "
         "alongside d_h_central / h_h_central for the unperturbed point "
         "so callers get logL + grad in one pass. Per binary cost is "
         "1 central + 2*nparams perturbed get_ll_in_kernel calls; reuses "
         "the supplied A0/A1/B0/B1 bin-fold tables for all calls.")
    .def("gb_stft_get_ll", &GBComputationGroupWrap::gb_stft_get_ll,
         "STFT/Fresnel GB get_ll: (d|h),(h|h) per binary via on-the-fly TDI -> "
         "Fresnel transform on the STFT grid (STFTFresnel/STFTDomain primitives). "
         "f0/fdot0 are derived from the TDI phase (Doppler-corrected) when "
         "freq_from_tdi_phase=True, else from the astrophysical get_f/get_fdot.")
    .def("gb_stft_fill_global", &GBComputationGroupWrap::gb_stft_fill_global,
         "STFT/Fresnel GB fill_global: scatter 0.5*factor*fourier_value into a "
         "per-template STFT grid (num_templates, nchannels, num_times, num_freqs) "
         "via atomicAdd. Shares gb_stft_get_ll's inner loop, so feeding the "
         "result through STFTComputationGroup reproduces gb_stft_get_ll exactly.")
    .def("gb_stft_swap_ll", &GBComputationGroupWrap::gb_stft_swap_ll,
         "STFT/Fresnel GB swap_ll: the 5 RJMCMC source-swap inner-product terms "
         "per binary -- (d|h_add), (d|h_remove), (h_add|h_add), "
         "(h_remove|h_remove), (h_add|h_remove) -- summed over the union of the "
         "add/remove side-bands. f0/fdot0 are derived per track from its own TDI "
         "phase (Doppler-corrected) when freq_from_tdi_phase=True. With "
         "params_add==params_remove all terms reduce to gb_stft_get_ll's "
         "(d|h),(h|h).")
    .def("gb_stft_get_ll_grad", &GBComputationGroupWrap::gb_stft_get_ll_grad,
         "STFT/Fresnel GB get_ll_grad: per-parameter central finite-difference "
         "gradient of logL = Re(d|h) - 0.5*(h|h). param_eps[k] is the FD step "
         "for theta_k; eps_k <= 0 freezes dimension k. grad layout [num_bin, "
         "nparams]. Reuses gb_stft_get_ll's exact forward evaluation, so it "
         "reproduces a host-side central difference of gb_stft_get_ll.")
    .def("gb_stft_swap_ll_grad", &GBComputationGroupWrap::gb_stft_swap_ll_grad,
         "STFT/Fresnel GB swap_ll_grad: returns (grad_add, grad_remove), the "
         "per-binary central-difference derivatives of the swap scalar "
         "S = Re(d|h_add) - Re(d|h_remove) - 0.5*(h_add|h_add) "
         "- 0.5*(h_remove|h_remove) + Re(h_add|h_remove) w.r.t. theta_add and "
         "theta_remove (the other track held fixed). Matches the FD swap-grad "
         "convention; separate param_eps_add / param_eps_remove (eps_k <= 0 "
         "freezes).")
    .def("gb_stft_information_matrix", &GBComputationGroupWrap::gb_stft_information_matrix,
         "STFT/Fresnel GB Fisher matrix per source, 4 df Re sum conj(dh_i) invC dh_j, from "
         "four-point (or two-point) central differences of the fill_global template over "
         "the parameters in inds. info_out layout [num_bin, num_derivs, num_derivs]; "
         "param_eps[inds[d]] <= 0 gives a zero row and column.")
    .def("gb_stft_get_fstat_ll", &GBComputationGroupWrap::gb_stft_get_fstat_ll,
         "STFT/Fresnel GB F-statistic: builds the 4 Cornish & Crowder '05 basis "
         "filters (GB waveform at fixed extrinsic (A,iota,psi,phi0) = "
         "(2,pi/2,{0,pi/4,0,pi/4},{0,pi,3pi/2,pi/2}); intrinsic params copied) and "
         "returns N_i=(d|A_i) [num_bin,4] + the upper-triangle M_ij=(A_i|A_j) "
         "[num_bin,10] (re+im). Caller forms 2F = N^T M^-1 N. Internally a thin "
         "orchestration over 4x get_ll + 6x swap_ll, so byte-identical to those.")
    .def("gb_dffr_get_ll", &GBComputationGroupWrap::gb_dffr_get_ll,
         "DFFR GB get_ll: (d|h),(h|h) per binary on the consumer of gb_stft_get_ll, with the DFFR "
         "response on the grid's kinematics table. tdi_generation is 1 or 2 (TDIConfig.generation); "
         "linear_envelope and first_order_delays are the DFFR settings. time_node_degree above 0 interpolates "
         "the windowed transforms of every panel from its node segments (degree, longest panel in days, "
         "tolerance, guard bins); pixels and panels the nodes do not serve take the direct response. node_sums, "
         "node_start, node_width, uses_nodes and estimate are then the scratch of the node kernel for one chunk "
         "of `chunk` sources (gb_dffr_time_nodes_sizes); with degree 0 they may be empty.")
    .def("gb_dffr_fill_global", &GBComputationGroupWrap::gb_dffr_fill_global,
         "DFFR GB fill_global: adds factor times the DFFR pixel of every binary into the template "
         "grid (num_templates, nchannels, num_times, num_freqs), as gb_stft_fill_global does. Time nodes as "
         "for gb_dffr_get_ll.")
    .def("gb_dffr_swap_ll", &GBComputationGroupWrap::gb_dffr_swap_ll,
         "DFFR GB swap_ll: the 5 source-swap inner products per binary over the union of the "
         "add/remove bands, as gb_stft_swap_ll. rows_per_pass (32 or 16) sets the segment rows "
         "of each template's table on the GPU.")
    .def("gb_dffr_get_fstat_ll", &GBComputationGroupWrap::gb_dffr_get_fstat_ll,
         "DFFR GB F-statistic: N_i=(d|A_i) [num_bin,4] and the upper-triangle M_ij=(A_i|A_j) "
         "[num_bin,10] (re+im) of the four basis filters, as gb_stft_get_fstat_ll. "
         "rows_per_pass (32 or 16) as for gb_dffr_swap_ll.")
    .def("gb_dffr_get_fstat_terms", &GBComputationGroupWrap::gb_dffr_get_fstat_terms,
         "DFFR GB F-statistic from the two templates T+ and Tx (A = 2, iota = pi/2, phi0 = 0, "
         "psi = 0 or pi/4), which share their reception states: N [num_bin,4] and the upper "
         "triangle of M [num_bin,10] in the layout of gb_dffr_get_fstat_ll (real parts), and 2F "
         "[num_bin] in closed form. rows_per_pass (32 or 16) as for gb_dffr_swap_ll.")
    .def("gb_dffr_get_ll_grad", &GBComputationGroupWrap::gb_dffr_get_ll_grad,
         "DFFR GB get_ll_grad: central finite-difference gradient of logL = Re(d|h) - 0.5*(h|h) "
         "per parameter, as gb_stft_get_ll_grad; eps_k <= 0 freezes dimension k.")
    .def("gb_dffr_swap_ll_grad", &GBComputationGroupWrap::gb_dffr_swap_ll_grad,
         "DFFR GB swap_ll_grad: (grad_add, grad_remove) of the swap scalar, as "
         "gb_stft_swap_ll_grad. rows_per_pass (32 or 16) as for gb_dffr_swap_ll.")
    .def("gb_dffr_information_matrix", &GBComputationGroupWrap::gb_dffr_information_matrix,
         "DFFR GB Fisher matrix per source with the estimator of gb_stft_information_matrix: "
         "four-point (or two-point) central differences of the DFFR template over the parameters "
         "in inds, each stencil template equal to its fill_global template. info_out layout "
         "[num_bin, num_derivs, num_derivs]; param_eps[inds[d]] <= 0 gives a zero row and column. "
         "rows_per_pass (4 or 8) sets the segment rows per pass on the GPU.")
    .def("gb_dffr_analytic_information_matrix", &GBComputationGroupWrap::gb_dffr_analytic_information_matrix,
         "DFFR GB Fisher matrix per source, analytic: every derivative from dual-number tables and the moments "
         "M0 to M3 of the midpoint series, on each row's own band. info_out layout [num_bin, num_derivs, "
         "num_derivs]; param_eps[inds[d]] <= 0 gives a zero row and column, a positive step only marks the "
         "parameter active. rows_per_pass (16 or 32) sets the segment rows per pass on the GPU. tables holds the "
         "derivative tables of a chunk of sources (gb_dffr_analytic_table_bytes each) plus 16 bytes for the guard "
         "of the launch; its size sets the chunk. "
         "Raises ValueError when a reception state lies beyond the midpoint series (x = pi |alpha| (T/2)^2 > 1.2) "
         "or one source's tables and the guard do not fit. time_node_degree above 0 takes the moments of every panel from its "
         "node segments (as gb_dffr_get_ll; 16 rows per pass only).")
    .def("gb_dffr_analytic_table_bytes", &GBComputationGroupWrap::gb_dffr_analytic_table_bytes,
         "Bytes of the derivative tables of one source for gb_dffr_analytic_information_matrix.")
    .def("gb_dffr_fill_template", &GBComputationGroupWrap::gb_dffr_fill_template,
         "Diagnostic: the compact DFFR template (num_bin, 3, num_times, 2 n_side_bins + 1) of "
         "every binary from its band start per segment, and the band starts (num_bin, num_times). "
         "Bins outside the grid hold zero.")
    .def("gb_dffr_segment_table", &GBComputationGroupWrap::gb_dffr_segment_table,
         "Diagnostic: every bin-independent quantity of the DFFR segment table per binary and "
         "segment: effective frequencies, chirp rates and reference phasors of the 3 reception "
         "states; link amplitudes, envelope slopes, emission phasors and emission frequencies of "
         "the 6 links; the 18 TDI weights; and the band start.")
    .def("gb_dffr_time_nodes_sizes", &GBComputationGroupWrap::gb_dffr_time_nodes_sizes,
         "(num_panels, node sums per source, arena bytes, blocks per SM) of the time nodes of a call on the grid: "
         "the panels and the complex node sums per source of the node kernel's scratch, and the dynamic shared "
         "memory of a template of the time-node get_ll kernel with its blocks per SM on the current device (0 "
         "when a block does not fit, -1 on the CPU).")
    .def("gb_dffr_time_nodes_panels", &GBComputationGroupWrap::gb_dffr_time_nodes_panels,
         "Diagnostic: per binary and panel, the node-band start and width, whether the panel uses its nodes, "
         "and the leading Chebyshev coefficient of the channels relative to their largest value at the nodes.")
    .def("gb_dffr_time_nodes_layout", &GBComputationGroupWrap::gb_dffr_time_nodes_layout,
         "Diagnostic: the time-node layout the kernels form, into host arrays: panel_first_row "
         "(num_time_segments + 1 values) and node_rows, weights and leading_weights (num_time_segments * 16 "
         "values), [panel or segment][node]. Returns (num_panels, num_nodes).")
    ;
}


NB_MODULE(cgbgpu, m) {
    m.doc() = "GBGPU pybind11 backend. Hosts the GB-specific waveform + "
              "utils wrappers (gbgpu_utils / SharedMemoryGBGPU) plus the "
              "GBTDIonTheFly + GBComputationGroup machinery carved out of "
              "lisa-on-gpu at Phase 3L.7 (2026-06-04).";
    m.attr("TDI_XYZ") = TDI_XYZ;
    m.attr("TDI_AET") = TDI_AET;
    m.attr("TDI_AE") = TDI_AE;
    gbgpu_part(m);
}

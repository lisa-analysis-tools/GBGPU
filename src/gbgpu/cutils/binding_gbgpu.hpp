#ifndef __BINDING_GBGPU_HPP__
#define __BINDING_GBGPU_HPP__

// GBGPU pybind11 module surface.
//
// Sibling of BBHx's binding_bbhx.{hpp,cxx} -- BBHx had its skeleton on
// origin/pybind (commits 7c383e3 / 0543508 / bd9e127); GBGPU had no
// prior pybind work, so this file is built fresh against the post-
// Phase-3L LAT setup.
//
// LAT is the sole pybind11 registrant of the shared wrapper family
// (OrbitsWrap, TDIConfigWrap, LISAResponseWrap, the
// LISATDIonTheFly base, and FD/WDM/Spline Wraps). This TU consumes
// those via `#include "binding_flr.hpp"`. The single-registrant rule
// is enforced via `static_assert(!LISATOOLS_IS_WRAPPER_OWNER, ...)` in
// binding_gbgpu.cxx -- GBGPU never re-registers any LAT-owned class.
//
// GBGPU's cgbgpu module is reserved for GB-specific wrappers:
// gbgpu_utils, GBTDIonTheFly +
// GBComputationGroup + the gb_wdm_het_* chunked-heterodyne kernels
// + the gb_signal_het_* polyphase signal-heterodyne kernels from the
// in-flight v2 work.

// GBGPU-specific waveform/utils headers, included so the
// GBGPUComputationWrap method bodies can call out to the underlying free
// functions.
#include "gbgpu_utils.hh"        // fill_global_wrap, get_ll_wrap, swap_ll_diff_wrap

// Phase 3L.7g (2026-06-04): GB TDIonTheFly + GBComputationGroup
// arrived from lisa-on-gpu. The class declarations + kernel host wrappers
// live in gb_tdi_on_the_fly.hh (also in this cutils dir).
#include "gb_tdi_on_the_fly.hh"

// LAT-canonical pybind11 base + array typedefs + Orbits + TDIConfig wrappers.
// binding_flr.hpp provides ReturnPointerBase and array_type<T>; consuming TUs
// MUST leave LISATOOLS_IS_WRAPPER_OWNER at its default (0) to satisfy the
// per-TU static_assert (GBGPU never re-registers OrbitsWrap et al).
#include "lisatools_header_abi.hpp"
#include "binding_flr.hpp"
// Phase 3L.7g (2026-06-04): pybind11 Wrap base + dependent Wraps for the
// new GBTDIonTheFlyWrap + GBComputationGroupWrap classes. WDMSettingsWrap +
// FDDomainWrap + LISATDIonTheFlyWrap live in LAT (moved at Phase 3L.1-3L.6).
#include "binding_wdm_settings.hpp"   // WDMSettingsWrap
#include "binding_fd_domain.hpp"      // FDDomainWrap
#include "binding_lat_spline_tdi.hpp" // LISATDIonTheFlyWrap (parent of GBTDIonTheFlyWrap)

#include <string>
#include <stdexcept>
#include <iostream>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
#define GBGPUComputationWrap GBGPUComputationWrapGPU
// Phase 3L.7g aliases: shipped from lisa-on-gpu's binding_tof.hpp.
#define GBTDIonTheFlyWrap GBTDIonTheFlyWrapGPU
#define GBComputationGroupWrap GBComputationGroupWrapGPU
#else
#define GBGPUComputationWrap GBGPUComputationWrapCPU
#define GBTDIonTheFlyWrap GBTDIonTheFlyWrapCPU
#define GBComputationGroupWrap GBComputationGroupWrapCPU
#endif

// Unified GBGPU pybind11 wrapper. Inherits from ReturnPointerBase so
// every method body can use return_pointer / return_pointer_and_check_length
// (LAT-canonical implementations) to adapt array_type<T> -> raw pointer.
//
// Methods migrate in here one Cython module at a time. Already migrated
// (Phase GBGPU.pybind.bulk):
// - gbgpu_utils_wrap.pyx -> get_ll, fill_global, swap_ll_diff
//
// Phase 3L.7 lands GBTDIonTheFly + GBComputationGroup + gb_wdm_het_*
// chunked-heterodyne kernels here too.
class GBGPUComputationWrap : public ReturnPointerBase {
  public:
    GBGPUComputationWrap() = default;
    ~GBGPUComputationWrap() = default;

    // ---- gbgpu_utils.hh wrappers (migrated from gbgpu_utils_wrap.pyx) ----
    //
    // NOTE: the original Cython binding had no length checks (`wrapper()`
    // just extracted size_t pointers); the migrated wrappers below preserve
    // that behavior with `return_pointer` (no `_and_check_length` variant).
    // Tightening to checked-length variants is a follow-up.

    void get_ll(
        array_type<std::complex<double>> d_h,
        array_type<std::complex<double>> h_h,
        array_type<std::complex<double>> A_template,
        array_type<std::complex<double>> E_template,
        array_type<std::complex<double>> A_data,
        array_type<std::complex<double>> E_data,
        array_type<double> A_psd, array_type<double> E_psd, double df,
        array_type<int> start_ind, int M, int num_bin,
        array_type<int> data_index, array_type<int> noise_index,
        int data_length)
    {
        get_ll_wrap(
            (cmplx*) return_pointer(d_h,          "d_h"),
            (cmplx*) return_pointer(h_h,          "h_h"),
            (cmplx*) return_pointer(A_template,   "A_template"),
            (cmplx*) return_pointer(E_template,   "E_template"),
            (cmplx*) return_pointer(A_data,       "A_data"),
            (cmplx*) return_pointer(E_data,       "E_data"),
            return_pointer(A_psd,        "A_psd"),
            return_pointer(E_psd,        "E_psd"),
            df,
            return_pointer(start_ind,    "start_ind"),
            M, num_bin,
            return_pointer(data_index,   "data_index"),
            return_pointer(noise_index,  "noise_index"),
            data_length);
    }

    void fill_global(
        array_type<std::complex<double>> A_glob,
        array_type<std::complex<double>> E_glob,
        array_type<std::complex<double>> A_template,
        array_type<std::complex<double>> E_template,
        array_type<int> start_ind, int M, int num_bin,
        array_type<int> group_index, int data_length)
    {
        fill_global_wrap(
            (cmplx*) return_pointer(A_glob,     "A_glob"),
            (cmplx*) return_pointer(E_glob,     "E_glob"),
            (cmplx*) return_pointer(A_template, "A_template"),
            (cmplx*) return_pointer(E_template, "E_template"),
            return_pointer(start_ind,   "start_ind"),
            M, num_bin,
            return_pointer(group_index, "group_index"),
            data_length);
    }

    void swap_ll_diff(
        array_type<std::complex<double>> d_h_remove,
        array_type<std::complex<double>> d_h_add,
        array_type<std::complex<double>> add_remove,
        array_type<std::complex<double>> remove_remove,
        array_type<std::complex<double>> add_add,
        array_type<std::complex<double>> A_remove,
        array_type<std::complex<double>> E_remove,
        array_type<int> start_ind_all_remove,
        array_type<std::complex<double>> A_add,
        array_type<std::complex<double>> E_add,
        array_type<int> start_ind_all_add,
        array_type<std::complex<double>> A_data,
        array_type<std::complex<double>> E_data,
        array_type<double> A_psd, array_type<double> E_psd,
        double df, int M, int num_bin,
        array_type<int> data_index, array_type<int> noise_index,
        int data_length)
    {
        swap_ll_diff_wrap(
            (cmplx*) return_pointer(d_h_remove,    "d_h_remove"),
            (cmplx*) return_pointer(d_h_add,       "d_h_add"),
            (cmplx*) return_pointer(add_remove,    "add_remove"),
            (cmplx*) return_pointer(remove_remove, "remove_remove"),
            (cmplx*) return_pointer(add_add,       "add_add"),
            (cmplx*) return_pointer(A_remove,      "A_remove"),
            (cmplx*) return_pointer(E_remove,      "E_remove"),
            return_pointer(start_ind_all_remove, "start_ind_all_remove"),
            (cmplx*) return_pointer(A_add,         "A_add"),
            (cmplx*) return_pointer(E_add,         "E_add"),
            return_pointer(start_ind_all_add,    "start_ind_all_add"),
            (cmplx*) return_pointer(A_data,        "A_data"),
            (cmplx*) return_pointer(E_data,        "E_data"),
            return_pointer(A_psd, "A_psd"), return_pointer(E_psd, "E_psd"),
            df, M, num_bin,
            return_pointer(data_index,  "data_index"),
            return_pointer(noise_index, "noise_index"),
            data_length);
    }

};

// ============================================================================
// Phase 3L.7g (2026-06-04): GB carve-out from lisa-on-gpu's binding_tof.hpp.
//
// `class GBTDIonTheFlyWrap` -- pybind11 wrapper around `GBTDIonTheFly`
//   (declared in gb_tdi_on_the_fly.hh). Inherits from LAT-owned
//   `LISATDIonTheFlyWrap` (binding_lat_spline_tdi.hpp). Methods:
//   - `run_wave_tdi_wrap` : time-domain TDI per binary (dense rfft path).
//   - `run_fd_wave_tdi_wrap` : sparse heterodyne FD TDI (v2 polyphase entry).
//   - `get_buffer_size` / `get_fd_buffer_size`.
//
// `class GBComputationGroupWrap` -- pybind11 wrapper around
//   `GBComputationGroup` (declared in gb_tdi_on_the_fly.hh). Hosts the
//   FD chunked-likelihood, WDM-heterodyne chunked-likelihood, and signal-
//   heterodyne (v2 polyphase) wraps.
//
// SOBBHTDIonTheFlyWrap + SOBBHComputationGroupWrap stay in lisa-on-gpu
// until Phase 3L.8 moves them to BBHx.
// ============================================================================

class GBTDIonTheFlyWrap : public LISATDIonTheFlyWrap {
  public:
    GBTDIonTheFly *waveform;
    double T;
    double t_ref;

    GBTDIonTheFlyWrap(OrbitsWrap *orbits_, TDIConfigWrap *tdi_config_, double T_, double t_ref_): LISATDIonTheFlyWrap(orbits_, tdi_config_)
    {
        T = T_;
        t_ref = t_ref_;
        waveform = new GBTDIonTheFly(orbits_->orbits, tdi_config_->tdi_config, T_, t_ref_);
    };
    ~GBTDIonTheFlyWrap(){
        delete waveform;
    };

    void run_wave_tdi_wrap(
        array_type<std::complex<double>>tdi_channels_arr,
        array_type<double>tdi_amp, array_type<double>tdi_phase, array_type<double>phi_ref,
        array_type<double>params, array_type<double>t_arr, int N, int num_bin, int n_params, int nchannels
    );

    int get_buffer_size(int N){return waveform->get_gb_buffer_size(N);};

    // Heterodyne FD GB on a sparse time grid. Builds the slow positive-freq
    // signal in shared memory, FFTs it, and returns (num_bin, nchannels,
    // N_sparse) complex doubles plus the per-source dense-bin index k_f0 and
    // snapped carrier frequency f0_grid.
    // tukey_alpha: scipy.signal.windows.tukey alpha applied to the slow
    // signal before the in-place sparse FFT. Pass 0.05 (matching the dense
    // rfft path) when chaining into the v2 polyphase signal-het consumer;
    // 0.0 = rectangular reproduces pre-2026-06-03 behavior.
    void run_fd_wave_tdi_wrap(
        array_type<std::complex<double>> X_het,
        array_type<int>    k_f0_out,
        array_type<double> f0_grid_out,
        array_type<double> params,
        double t_start, double Tobs,
        int N_sparse, int num_bin, int n_params, int nchannels,
        double tukey_alpha);

    int get_fd_buffer_size(int N_sparse, int nchannels){
        return waveform->get_gb_fd_buffer_size(N_sparse, nchannels);
    }
};


class GBComputationGroupWrap: public GBComputationGroup, public ReturnPointerBase {
  public:

    // ---- FD analogs ---------------------------------------------------
    void gb_fd_fill_global(
        array_type<std::complex<double>> template_fill,
        OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
        FDDomainWrap *fd_wrap,
        array_type<double> params_all, array_type<int> data_index_all,
        array_type<double> factors_all,
        array_type<int> template_start_inds,
        int num_bin, int nparams, double T, double t_start, double t_ref,
        int N_sparse, int nchannels, double tukey_alpha, double edge_frac);

    void gb_fd_get_ll(
        array_type<double> d_h_out, array_type<double> h_h_out,
        OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
        FDDomainWrap *fd_wrap,
        array_type<double> params_all,
        array_type<int> data_index_all, array_type<int> noise_index_all,
        int num_bin, int nparams, double T, double t_start, double t_ref,
        int N_sparse, int nchannels, int tdi_type, double tukey_alpha,
        double edge_frac,
        // fused phase-max quadrature <d|h>(phi0+pi/2) (empty = off)
        array_type<double> d_h_im_out);

    void gb_fd_swap_ll(
        array_type<double> d_h_add_out, array_type<double> d_h_remove_out,
        array_type<double> add_add_out, array_type<double> remove_remove_out,
        array_type<double> add_remove_out,
        OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
        FDDomainWrap *fd_wrap,
        array_type<double> params_add_all, array_type<double> params_remove_all,
        array_type<int> data_index_all, array_type<int> noise_index_all,
        int num_bin, int nparams, double T, double t_start, double t_ref,
        int N_sparse, int nchannels, int tdi_type, double tukey_alpha,
        double edge_frac,
        // fused phase-max quadratures (ADD-linear terms; empty = off)
        array_type<double> d_h_add_im_out,
        array_type<double> add_remove_im_out);

    // Chain-rule parameter gradient of gb_fd_get_ll.
    // param_eps[k] is the per-parameter central-FD step (length nparams);
    // pass eps_k <= 0 to freeze parameter k.
    void gb_fd_get_ll_grad(
        array_type<double> grad_out,
        OrbitsWrap* orbits_wrap, TDIConfigWrap *tdi_config_wrap,
        FDDomainWrap *fd_wrap,
        array_type<double> params_all,
        array_type<int> data_index_all, array_type<int> noise_index_all,
        array_type<double> param_eps,
        int num_bin, int nparams, double T, double t_start, double t_ref,
        int N_sparse, int nchannels, int tdi_type);

    // ---- Chunked-heterodyne path (no lookup table) ----------------------
    // Geometry arrays (chunk_t_starts, chunk_keep_lo, chunk_keep_hi,
    // chunk_n_global_offset, wdm_window) are precomputed on the Python side
    // by ``gb_wdm_het.compute_chunk_geometry`` / ``compute_wdm_window``.
    // ``grid_dim`` is the CUDA launch grid size (chosen via
    // ``chunked_het_grid_dim``); pass anything > 0 on CPU (ignored).
    void gb_wdm_het_fill_global(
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
        int m_band_half_width, bool active_band,
        // task-b per-band slab (chunked_het.py always passes: 0 + empty = off).
        int Nf_slab, array_type<int> slab_min_f);

    void gb_wdm_het_get_ll(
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
        int m_band_half_width,
        // task-b per-band slab (chunked_het.py always passes: 0 + empty = off).
        int Nf_slab, array_type<int> slab_min_f,
        // fused phase-max quadrature <d|h>(phi0+pi/2) (empty = off).
        array_type<double> d_h_im_out,
        // shared-psd mirror (chunked_het.py always passes: 0 + empty = off).
        // invC_Nf > 0: invC is the parent's per-walker full-band plane
        // (invC_Nf layers, origin ind_min_f); invC_row[slot] = walker row.
        int invC_Nf, array_type<int> invC_row);

    void gb_wdm_het_swap_ll(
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
        int m_band_half_width,
        // task-b per-band slab (chunked_het.py always passes: 0 + empty = off).
        int Nf_slab, array_type<int> slab_min_f,
        // fused phase-max quadratures (ADD-linear terms; empty = off).
        array_type<double> d_h_add_im_out,
        array_type<double> add_remove_im_out,
        // shared-psd mirror (chunked_het.py always passes: 0 + empty = off).
        int invC_Nf, array_type<int> invC_row);

    void gb_wdm_het_get_fstat_ll(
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
        double tukey_alpha, int grid_dim, int m_band_half_width,
        // task-b per-band slab (chunked_het.py always passes: 0 + empty = off).
        int Nf_slab, array_type<int> slab_min_f,
        // Basis-filter fold (chunked_het.py always passes; 0 = OFF = the
        // default unfolded 4-generation path, bit-for-bit the pre-fold
        // kernel). See the FOLD note in lat_chunked_het_kernels.hh.
        int fstat_fold,
        // Orbit spline-cache density per chunk (chunked_het.py always
        // passes; 0 = direct orbit lookups). Same contract as get_ll's
        // N_cp_orbit.
        int N_cp_orbit,
        // shared-psd mirror (chunked_het.py always passes: 0 + empty = off).
        int invC_Nf, array_type<int> invC_row);

    // Signal-heterodyne (v2 polyphase) -- Stage 1 (CPU-only):
    // takes precomputed rfft(Tukey * td_cand) as input. Production will move
    // FD generation into the kernel via a sparse-spline absolute-FD source
    // (Stage 2 -- GBAbsoluteFD; ~256-1024 knots/year, no per-source global FD).
    void gb_signal_het_get_ll(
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
        int n_rfft, double max_r);

    // Stage 2a -- sparse-FD entry: consumes X_het (length N_sparse_fd per
    // binary per channel) + per-binary k_f0 instead of the dense rfft.
    // The polyphase fold iterates only the N_sparse_fd bins (the source's
    // intrinsic spectral support around f0).
    void gb_signal_het_get_ll_sparse(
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
        int N_sparse_fd, double max_r);

    // Stage 2b -- in-kernel sparse-FD signal-het. Fuses gb_run_fd_wave_tdi
    // with polyphase + bin-fold using a transient buffer for X_het (no
    // per-source FD storage in global memory). Takes a GBTDIonTheFlyWrap*
    // and unboxes to the underlying GBTDIonTheFly pointer internally.
    // tukey_alpha: Python pushes the same alpha used on the dense
    // rfft(Tukey*td) side so the sparse-FD heterodyne windowing matches.
    void gb_signal_het_get_ll_in_kernel(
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
        int N_sparse_fd, double tukey_alpha, double max_r, int project_real,
        int n_cp_sig, array_type<double> d_h_im_out);

    // Signal-het V3 -- ratio-spline candidate build: raw TDI at n_nodes for
    // candidate + reference, cubic ratio splines, r straight into the v2
    // bin-fold (no FFT / polyphase / division). Same stash arrays as the
    // v2 in-kernel entry minus the window (no polyphase).
    void gb_signal_het_v3_get_ll(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> d_h_out, array_type<double> h_h_out,
        array_type<std::complex<double>> c0_sparse_all,
        array_type<std::complex<double>> A0_all,
        array_type<std::complex<double>> A1_all,
        array_type<std::complex<double>> B0_all,
        array_type<std::complex<double>> B1_all,
        array_type<std::complex<double>> B0nc_all,
        array_type<std::complex<double>> B1nc_all,
        array_type<int> n_sparse_local_arr,
        array_type<double> params_cand_all,
        array_type<double> params_ref_all,
        array_type<int> data_index_all,
        int num_bin, int num_data,
        int n_nodes, int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        int m_active_half_width,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels, int tdi_type, int project_real,
        array_type<double> d_h_im_out);

    void gb_signal_het_v4_get_ll(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> d_h_out, array_type<double> h_h_out,
        array_type<std::complex<double>> c0_sparse_all,
        array_type<std::complex<double>> A0_all,
        array_type<std::complex<double>> A1_all,
        array_type<std::complex<double>> B0_all,
        array_type<std::complex<double>> B1_all,
        array_type<std::complex<double>> B0nc_all,
        array_type<std::complex<double>> B1nc_all,
        array_type<int> n_sparse_local_arr,
        array_type<double> band_w, array_type<int> band_j0, int band_len,
        array_type<double> params_cand_all,
        array_type<double> params_ref_all,
        array_type<int> data_index_all,
        int num_bin, int num_data,
        int n_nodes, int n_knots, int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        int m_active_half_width,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels, int tdi_type, int project_real,
        array_type<double> d_h_im_out);

    // Signal-het V5 -- v4-banded with the per-candidate fold scratch
    // eliminated. Same argument shape as v4 with ``c0_sparse_all`` replaced
    // by ``c0_mask_all`` -- the bit-packed |c0| row-floor mask that
    // setup_in_model precomputes, which is all the scorer needs from c0 --
    // plus the trailing ``v5_mode`` selector (1 = phase-aliased shared
    // arena, 2 = flat carve / occupancy control). Stash arrays are COMPACT
    // per-reference windows of width ``W_slab`` with per-reference
    // active-local origins ``w_lo_arr`` (full-band stash = W_slab ==
    // Nf_active + all-zero w_lo).
    void gb_signal_het_v5_get_ll(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> d_h_out, array_type<double> h_h_out,
        array_type<uint64_t> c0_mask_all,
        array_type<std::complex<double>> A0_all,
        array_type<std::complex<double>> A1_all,
        array_type<std::complex<double>> B0_all,
        array_type<std::complex<double>> B1_all,
        array_type<std::complex<double>> B0nc_all,
        array_type<std::complex<double>> B1nc_all,
        array_type<int> n_sparse_local_arr,
        array_type<double> band_w, array_type<int> band_j0, int band_len,
        array_type<double> params_cand_all,
        array_type<double> params_ref_all,
        array_type<int> data_index_all,
        array_type<int> w_lo_arr,
        int num_bin, int num_data,
        int n_nodes, int n_knots, int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int W_slab, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        int m_active_half_width,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels, int tdi_type, int project_real,
        int v5_mode, array_type<double> d_h_im_out);

    // Signal-het F-STAT: per-candidate (N (num_bin, 4), M_upper
    // (num_bin, 10)) for the 4 Cornish & Crowder basis filters against
    // SHARED heterodyne references (v5 machinery; 2 node stages + exact
    // phi0 rotation at fstat_mode = 0, 4 independent stages at 1). Stash
    // arrays are COMPACT per-reference windows of width ``W_slab`` with
    // per-reference active-local origins ``w_lo_arr`` (full-band stash =
    // W_slab == Nf_active + all-zero w_lo).
    void gb_signal_het_fstat_get_ll(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> N_out, array_type<double> M_out,
        array_type<uint64_t> c0_mask_all,
        array_type<std::complex<double>> A0_all,
        array_type<std::complex<double>> A1_all,
        array_type<std::complex<double>> B0_all,
        array_type<std::complex<double>> B1_all,
        array_type<std::complex<double>> B0nc_all,
        array_type<std::complex<double>> B1nc_all,
        array_type<int> n_sparse_local_arr,
        array_type<double> band_w, array_type<int> band_j0, int band_len,
        array_type<double> params_cand_all,
        array_type<double> params_ref_all,
        array_type<int> data_index_all,
        array_type<int> w_lo_arr,
        int num_bin, int num_data,
        int n_nodes, int n_knots, int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int W_slab, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        int m_active_half_width,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels, int tdi_type, int project_real,
        int fstat_mode);

    // Signal-het fill_global. Reuses Stage 2b's FD + polyphase machinery to
    // build r at sparse n, then linear-interpolates r to the dense WDM
    // time grid, re-rotates the carrier, multiplies by the stored full
    // c0_dense_complex on the active band, takes Re, and scatters into the
    // (num_data, nchannels, Nf, Nt) template_fill buffer. factors_all
    // scales each binary's contribution; data_index_all routes each binary
    // to a template slab. tukey_alpha is required, no default -- pass the
    // value used to window the dense rfft on the analysis side.
    void gb_signal_het_fill_global_in_kernel(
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
        int N_sparse_fd, double tukey_alpha, double max_r);

    // Reference producer: emit the reference WDM c0 (sparse + dense complex) from
    // the REFERENCE params via the backend FD-gen + polyphase -- replaces the
    // Python polyphase. c0_sparse_out (num_data,nch,Nf_active,N_sparse_t);
    // c0_dense_out (num_data,nch,Nf_active,Nt_active).
    void gb_signal_het_make_reference(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<std::complex<double>> c0_sparse_out,
        array_type<std::complex<double>> c0_dense_out,
        array_type<double> wdm_window,
        array_type<int> n_sparse_local_arr,
        array_type<int> w_lo_arr,
        array_type<double> params_ref_all,
        int num_data,
        int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels,
        int N_sparse_fd, double tukey_alpha, int n_cp_sig);

    // GB direct-to-WDM LOOKUP scorer (gb_lookup_get_ll_wrap): d_h / h_h (and the
    // phase quadrature d_h_im when non-empty) of num_bin rows against their
    // data / invC slabs. slab_lo empty = full band; invC_row empty = per-slot
    // invC (non-empty: shared-psd mirror rows, W_invC = Nf_active).
    void gb_lookup_get_ll(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> d_h_out, array_type<double> h_h_out,
        array_type<double> d_h_im_out,
        array_type<double> params,
        array_type<int> data_index, array_type<int> noise_index,
        array_type<double> data, array_type<double> invC,
        array_type<int> slab_lo, array_type<int> invC_row,
        int W_slab, int W_invC, int n_slots_d, int n_slots_c,
        int num_bin, int nparams, int nchannels,
        int n_nodes, double t_node0, double dt_node,
        double t0, double layer_dt, double layer_df,
        int ind_min_t, int Nt_active, int ind_min_f, int ind_max_f,
        int num_m_layers, int k1, int k_coarse,
        array_type<double> coeff_c, array_type<double> coeff_s,
        int FD, int FF, double fdot0, double dfdot, double f0, double df,
        double f_lo, double f_hi, int ref_odd, double fdot_lo, double fdot_hi);

    // Sig-het v5 carrier reference from the lookup table (gb_lookup_get_ll_wrap in
    // carrier-reference mode).
    void gb_lookup_carrier_ref(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<std::complex<double>> c0_dense_out,
        array_type<std::complex<double>> c1_dense_out,
        array_type<double> params, array_type<int> ref_w_lo, int W_ref,
        int num_bin, int nparams, int nchannels,
        int n_nodes, double t_node0, double dt_node,
        double t0, double layer_dt, double layer_df,
        int ind_min_t, int Nt_active, int ind_min_f, int ind_max_f,
        int num_m_layers, int k_coarse,
        array_type<double> coeff_c, array_type<double> coeff_s,
        int FD, int FF, double fdot0, double dfdot, double f0, double df,
        double f_lo, double f_hi, int ref_odd, double fdot_lo, double fdot_hi);

    // GB lookup FILL (gb_lookup_get_ll_wrap in fill mode).
    void gb_lookup_fill(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<double> fill_out, array_type<double> factors,
        array_type<double> params, array_type<int> data_index,
        array_type<int> slab_lo, int W_slab, int n_slots_d,
        int num_bin, int nparams, int nchannels,
        int n_nodes, double t_node0, double dt_node,
        double t0, double layer_dt, double layer_df,
        int ind_min_t, int Nt_active, int ind_min_f, int ind_max_f,
        int num_m_layers, int k1, int k_coarse,
        array_type<double> coeff_c, array_type<double> coeff_s,
        int FD, int FF, double fdot0, double dfdot, double f0, double df,
        double f_lo, double f_hi, int ref_odd, double fdot_lo, double fdot_hi);

    // Carrier-mode reference producer: the FD build runs all ``nchannels`` but
    // only channel 0 is emitted (the carrier is channel-independent), plus the
    // packet first moment's dense transform (window -> wdm_window_dj) into
    // c1_dense_out. c0_sparse_out (num_data,1,Nf_active,N_sparse_t);
    // c0_dense_out / c1_dense_out (num_data,1,Nf_active,Nt_active).
    void gb_signal_het_make_reference_carrier(
        GBTDIonTheFlyWrap *tdi_wrap,
        array_type<std::complex<double>> c0_sparse_out,
        array_type<std::complex<double>> c0_dense_out,
        array_type<std::complex<double>> c1_dense_out,
        array_type<double> wdm_window,
        array_type<double> wdm_window_dj,
        array_type<int> n_sparse_local_arr,
        array_type<int> w_lo_arr,
        array_type<double> params_ref_all,
        int num_data,
        int nparams, int f0_idx, int fdot_idx,
        int Nf, int Nt, int Nf_active, int Nt_active,
        int Nt_layer, int N_sparse_t, int stride,
        int ind_min_t, int ind_min_f,
        double layer_df, double dt,
        double T_obs, double t_start,
        int nchannels,
        int N_sparse_fd, double tukey_alpha, int n_cp_sig);

    // Signal-het central-difference gradient of logL = d_h - 0.5*h_h. Per
    // binary, performs 1 central + 2*nparams perturbed get_ll_in_kernel
    // evaluations. grad_out is (num_bin, nparams); d_h_central /
    // h_h_central are (num_bin,) and report the central evaluation so the
    // caller gets logL alongside the gradient in one pass. param_eps[k] <=
    // 0 freezes dimension k.
    void gb_signal_het_get_ll_grad_in_kernel(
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
        int N_sparse_fd, double tukey_alpha, double max_r);
};


// Module entry called from NB_MODULE(cgbgpu, m) in binding_gbgpu.cxx.
void gbgpu_part(nb::module_ &m);

#endif // __BINDING_GBGPU_HPP__

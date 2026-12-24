import numpy as np
cimport numpy as np

from gpubackendtools import wrapper

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "gbgpu_utils.hh":
    ctypedef void* cmplx 'cmplx'

    void fill_global_wrap(cmplx* A_glob, cmplx* E_glob, cmplx* A_template, cmplx* E_template,
                             int* start_ind_all, int M, int num_bin, int* group_index, int data_length);

    void get_ll_wrap(cmplx* d_h_in, cmplx* h_h_in,
                   cmplx* A_template, cmplx* E_template,
                   cmplx* A_data, cmplx* E_data,
                   double* A_psd, double* E_psd, double df,
                   int* start_ind, int M, int num_bin, int* data_index, int* noise_index, int data_length);

    void fastgb_wave_wrap(cmplx* XYZf, cmplx* AETf, int* start_inds,
                          const double* params,
                          const double* tm, const double* P_cat, const double* r_arms,
                          double T, double armlength, int N, int num_bin, int tdi2);

def get_ll(*args, **kwargs):

    (   
        d_h, h_h,
        A_template, E_template,
        A_data, E_data,
        A_psd, E_psd, df,
        start_ind, M, num_bin, 
        data_index, noise_index, 
        data_length 
    ), tkwargs = wrapper(*args, **kwargs)

    cdef size_t d_h_in = d_h
    cdef size_t h_h_in = h_h
    cdef size_t A_template_in = A_template
    cdef size_t E_template_in = E_template
    cdef size_t A_data_in = A_data
    cdef size_t E_data_in = E_data
    cdef size_t A_psd_in = A_psd
    cdef size_t E_psd_in = E_psd
    cdef size_t start_ind_in = start_ind
    cdef size_t data_index_in = data_index
    cdef size_t noise_index_in = noise_index

    get_ll_wrap(<cmplx*> d_h_in, <cmplx*> h_h_in,
            <cmplx*> A_template_in, <cmplx*> E_template_in,
            <cmplx*> A_data_in, <cmplx*> E_data_in,
            <double*> A_psd_in, <double*> E_psd_in, df,
            <int*> start_ind_in, M, num_bin, <int*> data_index_in, <int*> noise_index_in, data_length);


def fill_global(*args, **kwargs):

    (
        A_glob, E_glob,
        A_template, E_template,
        start_ind, M, num_bin, 
        group_index, data_length
    ), tkwargs = wrapper(*args, **kwargs)
    
    cdef size_t A_template_in = A_template
    cdef size_t E_template_in = E_template
    cdef size_t A_glob_in = A_glob
    cdef size_t E_glob_in = E_glob
    cdef size_t start_ind_in = start_ind
    cdef size_t group_index_in = group_index

    fill_global_wrap(<cmplx*> A_glob_in, <cmplx*> E_glob_in,
            <cmplx*> A_template_in, <cmplx*> E_template_in,
            <int*> start_ind_in, M, num_bin, <int*>group_index_in, data_length);


def fastgb_wave(*args, **kwargs):

    (
        XYZf, AETf, start_inds,
        params,
        tm, P_cat, r_arms,
        T, armlength, N, num_bin, tdi2
    ), tkwargs = wrapper(*args, **kwargs)

    cdef size_t XYZf_in = XYZf
    cdef size_t AETf_in = AETf
    cdef size_t start_inds_in = start_inds
    cdef size_t params_in = params
    cdef size_t tm_in = tm
    cdef size_t P_cat_in = P_cat
    cdef size_t r_arms_in = r_arms

    fastgb_wave_wrap(
        <cmplx*> XYZf_in, <cmplx*> AETf_in, <int*> start_inds_in,
        <const double*> params_in,
        <const double*> tm_in, <const double*> P_cat_in, <const double*> r_arms_in,
        T, armlength, N, num_bin, tdi2,
    )

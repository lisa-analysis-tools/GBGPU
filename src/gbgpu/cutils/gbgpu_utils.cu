// Code by Michael Katz. Based on code by Travis Robson, Neil Cornish, Tyson Littenberg, Stas Babak

// imports
#include "stdio.h"
#include <cmath>

#include "gbgpu_utils.hh"
#include "global.h"
#include "LISA.h"
#include "cuda_complex.hpp"

#define NUM_THREADS 256
#define GBGPU_C_SI 299792458.0
#define GBGPU_PI 3.141592653589793238462643383279502884
#define GBGPU_TWO_PI 6.283185307179586476925286766559005768

CUDA_CALLABLE_MEMBER inline void fast_sincos(double x, double *s, double *c)
{
#ifdef __CUDACC__
    sincos(x, s, c);
#else
    *s = std::sin(x);
    *c = std::cos(x);
#endif
}

CUDA_CALLABLE_MEMBER inline unsigned int bit_reverse(unsigned int v, int log2n)
{
#ifdef __CUDACC__
    return __brev(v) >> (32 - log2n);
#else
    unsigned int r = 0;
    for (int k = 0; k < log2n; ++k)
    {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
#endif
}

// Add functionality for proper summation in the kernel
#ifdef __CUDACC__
CUDA_DEVICE
double atomicAddDouble(double *address, double val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long *address_as_ull =
        (unsigned long long *)address;
    unsigned long long old = *address_as_ull, assumed;

    do
    {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val +
                                             __longlong_as_double(assumed)));

        // Note: uses integer comparison to avoid hang in case of NaN (since NaN != NaN)
    } while (assumed != old);

    return __longlong_as_double(old);
#endif
}
#endif

// Add functionality for proper summation in the kernel
CUDA_DEVICE
void atomicAddComplex(cmplx *a, cmplx b)
{
    // transform the addresses of real and imag. parts to double pointers
    double *x = (double *)a;
    double *y = x + 1;
    // use atomicAdd for double variables

#ifdef __CUDACC__
    atomicAddDouble(x, b.real());
    atomicAddDouble(y, b.imag());
#else
    *x += b.real();
    *y += b.imag();
#endif
}

// calculate batched log likelihood
CUDA_KERNEL
void fill_global(cmplx *A_glob, cmplx *E_glob, cmplx *A_template, cmplx *E_template, int *start_ind_all, int M, int num_bin, int *group_index, int data_length)
{
    // prepare loop based on CPU/GPU
    int start, end, increment;
#ifdef __CUDACC__

    start = blockIdx.x * blockDim.x + threadIdx.x;
    end = num_bin;
    increment = blockDim.x * gridDim.x;

#else

    start = 0;
    end = num_bin;
    increment = 1;

#endif
    for (int bin_i = start;
         bin_i < end;
         bin_i += increment)
    {

        // get start index in frequency array
        int start_ind = start_ind_all[bin_i];
        int group_i = group_index[bin_i];

        for (int i = 0;
             i < M;
             i += 1)
        {
            int j = start_ind + i;

            if ((j >= data_length) || (j < 0))
            {
                continue;
            }
            cmplx temp_A = A_template[i * num_bin + bin_i];
            cmplx temp_E = E_template[i * num_bin + bin_i];

            int ind_out = group_i * data_length + j;
            atomicAddComplex(&A_glob[ind_out], temp_A);
            atomicAddComplex(&E_glob[ind_out], temp_E);
            // printf("CHECK: %d %e %e %d %d %d %d %d %d\n", bin_i, A_template[i * num_bin + bin_i], temp_A, group_i, data_length, j, num_groups, per_group, i);
        }
    }
}

// wrapper for log likelihood
void fill_global_wrap(cmplx *A_glob, cmplx *E_glob, cmplx *A_template, cmplx *E_template, int *start_ind_all, int M, int num_bin, int *group_index, int data_length)
{
// GPU / CPU difference
#ifdef __CUDACC__

    int num_blocks = (num_bin + NUM_THREADS - 1) / NUM_THREADS;

    fill_global<<<num_blocks, NUM_THREADS>>>(
        A_glob, E_glob, A_template, E_template, start_ind_all, M, num_bin, group_index, data_length);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());

#else

    fill_global(
        A_glob, E_glob, A_template, E_template, start_ind_all, M, num_bin, group_index, data_length);

#endif
}

// calculate batched log likelihood
CUDA_KERNEL
void get_ll(cmplx *d_h, cmplx *h_h, cmplx *A_template, cmplx *E_template, cmplx *A_data, cmplx *E_data, double *A_psd, double *E_psd, double df, int *start_ind_all, int M, int num_bin, int *data_index, int *noise_index, int data_length)
{
    // prepare loop based on CPU/GPU
    int start, end, increment;
#ifdef __CUDACC__

    start = blockIdx.x * blockDim.x + threadIdx.x;
    end = num_bin;
    increment = blockDim.x * gridDim.x;

#else

    start = 0;
    end = num_bin;
    increment = 1;

#endif
    for (int bin_i = start;
         bin_i < end;
         bin_i += increment)
    {

        // get start index in frequency array
        int start_ind = start_ind_all[bin_i];
        int data_offset = data_index[bin_i] * data_length;
        int noise_offset = noise_index[bin_i] * data_length;

        // initialize likelihood
        double h_h_real = 0.0;
        cmplx d_h_temp(0.0, 0.0);
        for (int i = 0;
             i < M;
             i += 1)
        {
            int j = start_ind + i;
            if ((j >= data_length) || (j < 0))
            {
                continue;
            }

            double inv_A_noise = 1.0 / A_psd[noise_offset + j];
            double inv_E_noise = 1.0 / E_psd[noise_offset + j];

            // calculate h term
            cmplx h_A = A_template[i * num_bin + bin_i];
            cmplx h_E = E_template[i * num_bin + bin_i];

            cmplx d_A = A_data[data_offset + j];
            cmplx d_E = E_data[data_offset + j];

            // get <d|h> term
            d_h_temp += (gcmplx::conj(d_A) * h_A) * inv_A_noise;
            d_h_temp += (gcmplx::conj(d_E) * h_E) * inv_E_noise;

            // <h|h> is strictly real: |h_A|^2 / S_A + |h_E|^2 / S_E
            h_h_real += (h_A.real() * h_A.real() + h_A.imag() * h_A.imag()) * inv_A_noise;
            h_h_real += (h_E.real() * h_E.real() + h_E.imag() * h_E.imag()) * inv_E_noise;
        }

        // read out
        double scale = 4.0 * df;
        d_h[bin_i] = scale * d_h_temp;
        h_h[bin_i] = cmplx(scale * h_h_real, 0.0);
    }
}

// wrapper for log likelihood
void get_ll_wrap(cmplx *d_h, cmplx *h_h,
                 cmplx *A_template, cmplx *E_template,
                 cmplx *A_data, cmplx *E_data,
                 double *A_psd, double *E_psd, double df,
                 int *start_ind, int M, int num_bin, int *data_index, int *noise_index, int data_length)
{
// GPU / CPU difference
#ifdef __CUDACC__

    int num_blocks = (num_bin + NUM_THREADS - 1) / NUM_THREADS;

    get_ll<<<num_blocks, NUM_THREADS>>>(
        d_h, h_h, A_template, E_template, A_data, E_data, A_psd, E_psd, df, start_ind, M, num_bin, data_index, noise_index, data_length);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());

#else

    get_ll(
        d_h, h_h, A_template, E_template, A_data, E_data, A_psd, E_psd, df, start_ind, M, num_bin, data_index, noise_index, data_length);

#endif
}

// ============================================================================
// Fused FastGB Waveform + Shared-Memory Radix-2 FFT + TDI-1/2 + AET Kernel
// ============================================================================
// Computes the entire circular FastGB frequency-domain TDI waveform (X, Y, Z
// and A, E, T channels + start_inds) in a single fused pass for power-of-2
// N in [2, 1024]. Eliminates all intermediate (B, 3, N) global-memory buffers,
// separate FFT/fftshift passes, and Python/CuPy launch overhead.

#ifdef __CUDACC__
CUDA_KERNEL
void fastgb_wave_kernel(
    cmplx *__restrict__ XYZf,
    cmplx *__restrict__ AETf,
    int *__restrict__ start_inds,
    const double *__restrict__ params,
    const double *__restrict__ tm,
    const double *__restrict__ P_cat,
    const double *__restrict__ r_arms,
    double T,
    double armlength,
    int N,
    int log2N,
    int num_bin,
    int tdi2)
{
    extern __shared__ double smem[];
    double *sh_re = smem;
    double *sh_im = smem + 3 * N;

    int b = blockIdx.x;
    if (b >= num_bin)
    {
        return;
    }

    // Per-binary scalar parameters from contiguous (9, num_bin) buffer (broadcast from L1)
    size_t B = (size_t)num_bin;
    double amp_b = params[0 * B + b];
    double inv_amp = 1.0 / amp_b;
    double f0_b = params[1 * B + b];
    double fdot_b = params[2 * B + b];
    double fddot_b = params[3 * B + b];
    double phi0_b = params[4 * B + b];
    double cosi = cos(params[5 * B + b]);
    double sin2psi, cos2psi;
    fast_sincos(2.0 * params[6 * B + b], &sin2psi, &cos2psi);

    double Aplus = amp_b * (1.0 + cosi * cosi);
    double Across = -2.0 * amp_b * cosi;
    double DP_re = Aplus * cos2psi;
    double DP_im = -Across * sin2psi;
    double DC_re = -Aplus * sin2psi;
    double DC_im = -Across * cos2psi;

    double theta_b = 0.5 * GBGPU_PI - params[8 * B + b];
    double sinth, costh, sinph, cosph;
    fast_sincos(theta_b, &sinth, &costh);
    fast_sincos(params[7 * B + b], &sinph, &cosph);

    double kx = -sinth * cosph;
    double ky = -sinth * sinph;
    double kz = -costh;
    double ux = costh * cosph;
    double uy = costh * sinph;
    double uz = -sinth;
    double vx = sinph;
    double vy = -cosph;

    double fstar_inv = (armlength * GBGPU_TWO_PI) / GBGPU_C_SI;
    double q_b = rint(f0_b * T);
    double om_b = __dmul_rn(GBGPU_TWO_PI, f0_b);
    double df_rad = __dmul_rn(GBGPU_TWO_PI, __ddiv_rn(q_b, T));
    double om_minus_df = __dsub_rn(om_b, df_rad);

    if (threadIdx.x == 0)
    {
        start_inds[b] = (int)llround(q_b - 0.5 * (double)N);
    }

    int stride_coord = 3 * N;
    for (int n = threadIdx.x; n < N; n += blockDim.x)
    {
        // 1. Spacecraft delays, instantaneous frequencies, and slow phases for sample n
        double t_n = tm[n];
        double fonfs[3];
        double ph_sc[3];
        for (int s = 0; s < 3; ++s)
        {
            int idx_s = s * N + n;
            double px = P_cat[idx_s];
            double py = P_cat[stride_coord + idx_s];
            double pz = P_cat[2 * stride_coord + idx_s];
            double kp = (kx * px + ky * py + kz * pz) / GBGPU_C_SI;
            double xi = t_n - kp;
            double xi2 = xi * xi;
            double fi = f0_b + fdot_b * xi + 0.5 * fddot_b * xi2;
            fonfs[s] = fi * fstar_inv;
            double argS = phi0_b
                          + om_minus_df * t_n
                          + (GBGPU_PI * fdot_b) * xi2
                          + ((GBGPU_PI / 3.0) * fddot_b) * (xi2 * xi);
            ph_sc[s] = om_b * kp - argS;
        }

        // 2. Forward (12, 23, 31) and reverse (21, 32, 13) link transfer functions in registers
        double Gf_re[3], Gf_im[3], Gr_re[3], Gr_im[3];
        for (int a = 0; a < 3; ++a)
        {
            int idx_a = a * N + n;
            double rx = r_arms[idx_a];
            double ry = r_arms[stride_coord + idx_a];
            double rz = r_arms[2 * stride_coord + idx_a];

            double kr = kx * rx + ky * ry + kz * rz;
            double ur = ux * rx + uy * ry + uz * rz;
            double vr = vx * rx + vy * ry;

            double dp = vr * vr - ur * ur;
            double dc = 2.0 * ur * vr;
            double A_re = dp * DP_re + dc * DC_re;
            double A_im = dp * DP_im + dc * DC_im;

            // Forward link (spacecraft a, +k.r)
            double arg_f = 0.5 * fonfs[a] * (1.0 + kr);
            double sinc_f = (fabs(arg_f) < 1e-12) ? 0.25 : (0.25 * sin(arg_f) / arg_f);
            double ef_im, ef_re;
            fast_sincos(-(arg_f + ph_sc[a]), &ef_im, &ef_re);
            Gf_re[a] = sinc_f * (ef_re * A_re - ef_im * A_im);
            Gf_im[a] = sinc_f * (ef_re * A_im + ef_im * A_re);

            // Reverse link (spacecraft (a + 1) % 3, -k.r)
            int sr = (a == 2) ? 0 : (a + 1);
            double arg_r = 0.5 * fonfs[sr] * (1.0 - kr);
            double sinc_r = (fabs(arg_r) < 1e-12) ? 0.25 : (0.25 * sin(arg_r) / arg_r);
            double er_im, er_re;
            fast_sincos(-(arg_r + ph_sc[sr]), &er_im, &er_re);
            Gr_re[a] = sinc_r * (er_re * A_re - er_im * A_im);
            Gr_im[a] = sinc_r * (er_re * A_im + er_im * A_re);
        }

        // 3. Assemble slow-part X, Y, Z directly into bit-reversed shared memory
        double f_n = f0_b + fdot_b * t_n + 0.5 * fddot_b * (t_n * t_n);
        double omL = f_n * fstar_inv;
        double sin_omL, cos_omL;
        fast_sincos(omL, &sin_omL, &cos_omL);
        double fctr_re = cos_omL;
        double fctr_im = -sin_omL;
        double k2 = 4.0 * omL * sin_omL * inv_amp;
        double f2_re = k2 * fctr_re;
        double f2_im = k2 * fctr_im;

        unsigned int br = bit_reverse((unsigned int)n, log2N);
        for (int c = 0; c < 3; ++c)
        {
            int prev = (c == 0) ? 2 : (c - 1);
            double d1_re = Gr_re[c] - Gf_re[prev];
            double d1_im = Gr_im[c] - Gf_im[prev];
            double d2_re = Gf_re[c] - Gr_re[prev];
            double d2_im = Gf_im[c] - Gr_im[prev];
            double s_re = d1_re + (d2_re * fctr_re - d2_im * fctr_im);
            double s_im = d1_im + (d2_re * fctr_im + d2_im * fctr_re);
            sh_re[c * N + br] = f2_re * s_re - f2_im * s_im;
            sh_im[c * N + br] = f2_re * s_im + f2_im * s_re;
        }
    }
    __syncthreads();

    // 4. In-shared-memory iterative Radix-2 Cooley-Tukey forward FFT
    int half_N = N >> 1;
    for (int half = 1; half < N; half <<= 1)
    {
        for (int idx = threadIdx.x; idx < half_N; idx += blockDim.x)
        {
            int j = idx & (half - 1);
            int i0 = ((idx - j) << 1) + j;
            int i1 = i0 + half;
            double angle = -GBGPU_PI * (double)j / (double)half;
            double wi, wr;
            fast_sincos(angle, &wi, &wr);
            for (int c = 0; c < 3; ++c)
            {
                int base = c * N;
                double u_r = sh_re[base + i0];
                double u_i = sh_im[base + i0];
                double v_r = sh_re[base + i1];
                double v_i = sh_im[base + i1];
                double t_r = wr * v_r - wi * v_i;
                double t_i = wr * v_i + wi * v_r;
                sh_re[base + i0] = u_r + t_r;
                sh_im[base + i0] = u_i + t_i;
                sh_re[base + i1] = u_r - t_r;
                sh_im[base + i1] = u_i - t_i;
            }
        }
        __syncthreads();
    }

    // 5. Fused fftshift + amplitude/TDI-2 scaling + A, E, T projection + coalesced store
    double fctr_s = (0.5 * T / (double)N) * amp_b;
    double sc_re = fctr_s;
    double sc_im = 0.0;
    if (tdi2)
    {
        double omegaL = GBGPU_TWO_PI * f0_b * (armlength / GBGPU_C_SI);
        double s2, c2;
        fast_sincos(2.0 * omegaL, &s2, &c2);
        // 2j * sin(2*omegaL) * exp(-2j*omegaL) = 2*sin(2*omegaL) * (sin(2*omegaL) + j*cos(2*omegaL))
        sc_re = fctr_s * (2.0 * s2 * s2);
        sc_im = fctr_s * (2.0 * s2 * c2);
    }

    size_t row_base = (size_t)b * 3 * (size_t)N;
    for (int n = threadIdx.x; n < N; n += blockDim.x)
    {
        int src = (n + half_N) & (N - 1);
        double Xr = sh_re[src], Xi = sh_im[src];
        double Yr = sh_re[N + src], Yi = sh_im[N + src];
        double Zr = sh_re[2 * N + src], Zi = sh_im[2 * N + src];

        double x_re = Xr * sc_re - Xi * sc_im;
        double x_im = Xr * sc_im + Xi * sc_re;
        double y_re = Yr * sc_re - Yi * sc_im;
        double y_im = Yr * sc_im + Yi * sc_re;
        double z_re = Zr * sc_re - Zi * sc_im;
        double z_im = Zr * sc_im + Zi * sc_re;

        size_t out_base = row_base + (size_t)n;
        XYZf[out_base] = cmplx(x_re, x_im);
        XYZf[out_base + N] = cmplx(y_re, y_im);
        XYZf[out_base + 2 * N] = cmplx(z_re, z_im);

        AETf[out_base] = cmplx((z_re - x_re) * invsqrt2, (z_im - x_im) * invsqrt2);
        AETf[out_base + N] = cmplx((x_re - 2.0 * y_re + z_re) * invsqrt6,
                                   (x_im - 2.0 * y_im + z_im) * invsqrt6);
        AETf[out_base + 2 * N] = cmplx((x_re + y_re + z_re) * invsqrt3,
                                       (x_im + y_im + z_im) * invsqrt3);
    }
}
#else
static void fastgb_wave_cpu(
    cmplx *XYZf,
    cmplx *AETf,
    int *start_inds,
    const double *params,
    const double *tm,
    const double *P_cat,
    const double *r_arms,
    double T,
    double armlength,
    int N,
    int log2N,
    int num_bin,
    int tdi2)
{
    double fstar_inv = (armlength * GBGPU_TWO_PI) / GBGPU_C_SI;
    int half_N = N >> 1;
    int stride_coord = 3 * N;
    size_t B = (size_t)num_bin;

    // Precompute bit-reversal table once per call
    unsigned int br_tab[1024];
    for (int n = 0; n < N; ++n)
    {
        br_tab[n] = bit_reverse((unsigned int)n, log2N);
    }

    double sh_re[3 * 1024];
    double sh_im[3 * 1024];

    for (int b = 0; b < num_bin; ++b)
    {
        double amp_b = params[0 * B + b];
        double inv_amp = 1.0 / amp_b;
        double f0_b = params[1 * B + b];
        double fdot_b = params[2 * B + b];
        double fddot_b = params[3 * B + b];
        double phi0_b = params[4 * B + b];
        double cosi = std::cos(params[5 * B + b]);
        double sin2psi, cos2psi;
        fast_sincos(2.0 * params[6 * B + b], &sin2psi, &cos2psi);

        double Aplus = amp_b * (1.0 + cosi * cosi);
        double Across = -2.0 * amp_b * cosi;
        double DP_re = Aplus * cos2psi;
        double DP_im = -Across * sin2psi;
        double DC_re = -Aplus * sin2psi;
        double DC_im = -Across * cos2psi;

        double theta_b = 0.5 * GBGPU_PI - params[8 * B + b];
        double sinth, costh, sinph, cosph;
        fast_sincos(theta_b, &sinth, &costh);
        fast_sincos(params[7 * B + b], &sinph, &cosph);

        double kx = -sinth * cosph;
        double ky = -sinth * sinph;
        double kz = -costh;
        double ux = costh * cosph;
        double uy = costh * sinph;
        double uz = -sinth;
        double vx = sinph;
        double vy = -cosph;

        double q_b = std::rint(f0_b * T);
        volatile double om_b_v = GBGPU_TWO_PI * f0_b;
        volatile double df_rad_v = GBGPU_TWO_PI * (q_b / T);
        double om_b = om_b_v;
        double om_minus_df = om_b - df_rad_v;
        start_inds[b] = (int)std::llround(q_b - 0.5 * (double)N);

        for (int n = 0; n < N; ++n)
        {
            double t_n = tm[n];
            double fonfs[3];
            double ph_sc[3];
            for (int s = 0; s < 3; ++s)
            {
                int idx_s = s * N + n;
                double px = P_cat[idx_s];
                double py = P_cat[stride_coord + idx_s];
                double pz = P_cat[2 * stride_coord + idx_s];
                double kp = (kx * px + ky * py + kz * pz) / GBGPU_C_SI;
                double xi = t_n - kp;
                double xi2 = xi * xi;
                double fi = f0_b + fdot_b * xi + 0.5 * fddot_b * xi2;
                fonfs[s] = fi * fstar_inv;
                double argS = phi0_b
                              + om_minus_df * t_n
                              + (GBGPU_PI * fdot_b) * xi2
                              + ((GBGPU_PI / 3.0) * fddot_b) * (xi2 * xi);
                ph_sc[s] = om_b * kp - argS;
            }

            double Gf_re[3], Gf_im[3], Gr_re[3], Gr_im[3];
            for (int a = 0; a < 3; ++a)
            {
                int idx_a = a * N + n;
                double rx = r_arms[idx_a];
                double ry = r_arms[stride_coord + idx_a];
                double rz = r_arms[2 * stride_coord + idx_a];

                double kr = kx * rx + ky * ry + kz * rz;
                double ur = ux * rx + uy * ry + uz * rz;
                double vr = vx * rx + vy * ry;

                double dp = vr * vr - ur * ur;
                double dc = 2.0 * ur * vr;
                double A_re = dp * DP_re + dc * DC_re;
                double A_im = dp * DP_im + dc * DC_im;

                double arg_f = 0.5 * fonfs[a] * (1.0 + kr);
                double sinc_f = (std::fabs(arg_f) < 1e-12) ? 0.25 : (0.25 * std::sin(arg_f) / arg_f);
                double ef_im, ef_re;
                fast_sincos(-(arg_f + ph_sc[a]), &ef_im, &ef_re);
                Gf_re[a] = sinc_f * (ef_re * A_re - ef_im * A_im);
                Gf_im[a] = sinc_f * (ef_re * A_im + ef_im * A_re);

                int sr = (a == 2) ? 0 : (a + 1);
                double arg_r = 0.5 * fonfs[sr] * (1.0 - kr);
                double sinc_r = (std::fabs(arg_r) < 1e-12) ? 0.25 : (0.25 * std::sin(arg_r) / arg_r);
                double er_im, er_re;
                fast_sincos(-(arg_r + ph_sc[sr]), &er_im, &er_re);
                Gr_re[a] = sinc_r * (er_re * A_re - er_im * A_im);
                Gr_im[a] = sinc_r * (er_re * A_im + er_im * A_re);
            }

            double f_n = f0_b + fdot_b * t_n + 0.5 * fddot_b * (t_n * t_n);
            double omL = f_n * fstar_inv;
            double sin_omL, cos_omL;
            fast_sincos(omL, &sin_omL, &cos_omL);
            double fctr_re = cos_omL;
            double fctr_im = -sin_omL;
            double k2 = 4.0 * omL * sin_omL * inv_amp;
            double f2_re = k2 * fctr_re;
            double f2_im = k2 * fctr_im;

            unsigned int br = br_tab[n];
            for (int c = 0; c < 3; ++c)
            {
                int prev = (c == 0) ? 2 : (c - 1);
                double d1_re = Gr_re[c] - Gf_re[prev];
                double d1_im = Gr_im[c] - Gf_im[prev];
                double d2_re = Gf_re[c] - Gr_re[prev];
                double d2_im = Gf_im[c] - Gr_im[prev];
                double s_re = d1_re + (d2_re * fctr_re - d2_im * fctr_im);
                double s_im = d1_im + (d2_re * fctr_im + d2_im * fctr_re);
                sh_re[c * N + br] = f2_re * s_re - f2_im * s_im;
                sh_im[c * N + br] = f2_re * s_im + f2_im * s_re;
            }
        }

        // In-cache iterative Radix-2 forward FFT for all 3 channels
        for (int half = 1; half < N; half <<= 1)
        {
            int step = half << 1;
            double d_ang = -GBGPU_PI / (double)half;
            double wstep_i, wstep_r;
            fast_sincos(d_ang, &wstep_i, &wstep_r);
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; ++j)
            {
                for (int i0 = j; i0 < N; i0 += step)
                {
                    int i1 = i0 + half;
                    for (int c = 0; c < 3; ++c)
                    {
                        int base = c * N;
                        double u_r = sh_re[base + i0];
                        double u_i = sh_im[base + i0];
                        double v_r = sh_re[base + i1];
                        double v_i = sh_im[base + i1];
                        double t_r = wr * v_r - wi * v_i;
                        double t_i = wr * v_i + wi * v_r;
                        sh_re[base + i0] = u_r + t_r;
                        sh_im[base + i0] = u_i + t_i;
                        sh_re[base + i1] = u_r - t_r;
                        sh_im[base + i1] = u_i - t_i;
                    }
                }
                double next_wr = wr * wstep_r - wi * wstep_i;
                wi = wr * wstep_i + wi * wstep_r;
                wr = next_wr;
            }
        }

        double fctr_s = (0.5 * T / (double)N) * amp_b;
        double sc_re = fctr_s;
        double sc_im = 0.0;
        if (tdi2)
        {
            double omegaL = GBGPU_TWO_PI * f0_b * (armlength / GBGPU_C_SI);
            double s2, c2;
            fast_sincos(2.0 * omegaL, &s2, &c2);
            sc_re = fctr_s * (2.0 * s2 * s2);
            sc_im = fctr_s * (2.0 * s2 * c2);
        }

        size_t row_base = (size_t)b * 3 * (size_t)N;
        for (int n = 0; n < N; ++n)
        {
            int src = (n + half_N) & (N - 1);
            double Xr = sh_re[src], Xi = sh_im[src];
            double Yr = sh_re[N + src], Yi = sh_im[N + src];
            double Zr = sh_re[2 * N + src], Zi = sh_im[2 * N + src];

            double x_re = Xr * sc_re - Xi * sc_im;
            double x_im = Xr * sc_im + Xi * sc_re;
            double y_re = Yr * sc_re - Yi * sc_im;
            double y_im = Yr * sc_im + Yi * sc_re;
            double z_re = Zr * sc_re - Zi * sc_im;
            double z_im = Zr * sc_im + Zi * sc_re;

            size_t out_base = row_base + (size_t)n;
            XYZf[out_base] = cmplx(x_re, x_im);
            XYZf[out_base + N] = cmplx(y_re, y_im);
            XYZf[out_base + 2 * N] = cmplx(z_re, z_im);

            AETf[out_base] = cmplx((z_re - x_re) * invsqrt2, (z_im - x_im) * invsqrt2);
            AETf[out_base + N] = cmplx((x_re - 2.0 * y_re + z_re) * invsqrt6,
                                       (x_im - 2.0 * y_im + z_im) * invsqrt6);
            AETf[out_base + 2 * N] = cmplx((x_re + y_re + z_re) * invsqrt3,
                                           (x_im + y_im + z_im) * invsqrt3);
        }
    }
}
#endif

void fastgb_wave_wrap(cmplx *XYZf, cmplx *AETf, int *start_inds,
                      const double *params,
                      const double *tm, const double *P_cat, const double *r_arms,
                      double T, double armlength, int N, int num_bin, int tdi2)
{
    int log2N = 0;
    for (int tmp = N; tmp > 1; tmp >>= 1)
    {
        ++log2N;
    }
#ifdef __CUDACC__
    int threads = (N < 256) ? N : 256;
    size_t smem_bytes = (size_t)(6 * N) * sizeof(double);
    fastgb_wave_kernel<<<num_bin, threads, smem_bytes>>>(
        XYZf, AETf, start_inds,
        params,
        tm, P_cat, r_arms,
        T, armlength, N, log2N, num_bin, tdi2);
    gpuErrchk(cudaGetLastError());
#else
    fastgb_wave_cpu(
        XYZf, AETf, start_inds,
        params,
        tm, P_cat, r_arms,
        T, armlength, N, log2N, num_bin, tdi2);
#endif
}

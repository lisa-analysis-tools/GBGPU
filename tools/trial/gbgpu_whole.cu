// For measuring only (branch trial-device-lto, option GBGPU_CUDA_WHOLE): all GPU sources of
// the module as one file, so that nvcc can compile it as a whole program, without -rdc.
#include "Detector.cu"
#undef NUM_THREADS // gbgpu_utils.cu has its own
#include "lat_tdi_on_the_fly.cu"
#include "Interpolate.cu"
#include "gbgpu_utils.cu"
#include "gb_tdi_on_the_fly.cu"

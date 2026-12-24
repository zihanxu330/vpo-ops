// NVCC or standalone Clang NVPTX. Keep the kernel ABI identical on both targets.
#if defined(__clang__) && !defined(__CUDACC__)
#define ENTRY extern "C" __attribute__((global))
#define INDEX (__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x())
#else
#define ENTRY extern "C" __global__
#define INDEX (blockIdx.x * blockDim.x + threadIdx.x)
#endif
#include "ghost.inc"

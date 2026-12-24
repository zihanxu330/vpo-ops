// HIP builds use hipcc. The standalone branch only supports offline codegen checks.
#if defined(VPO_OFFLINE)
#define ENTRY extern "C" __attribute__((global))
#define INDEX (__builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x())
#else
#include <hip/hip_runtime.h>
#define ENTRY extern "C" __global__
#define INDEX (blockIdx.x * blockDim.x + threadIdx.x)
#endif
#include "ghost.inc"

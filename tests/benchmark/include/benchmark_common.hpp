#ifdef CUDNN_BENCHMARK
#include "cudnn_benchmark.hpp"
#endif

#ifdef NVIDIA_PLATFORM
#include "../../hardcode/include/cuda/ops.h"
#endif

#ifdef INTEL_PLATFORM
#include <CL/sycl.hpp>
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_sycl.hpp"
#include "../../hardcode/include/oneapi/oneapi_base.hpp"
#endif

#ifdef AMD_PLATFORM
#define __HIP_PLATFORM_AMD__
#include "hip/hip_runtime.h"
#include "rocblas/rocblas.h"
#include "miopen/miopen.h"
#include "../../hardcode/include/rocm/ops.h"
#endif

#include "ops_benchmark.hpp"

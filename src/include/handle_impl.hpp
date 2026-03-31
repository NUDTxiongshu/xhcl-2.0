#ifndef __HANDLE_IMPL_HPP__
#define __HANDLE_IMPL_HPP__
#include "CL/sycl.hpp"
#include "xhcl/handle.hpp"
#include "xhcl/register.hpp"
#ifdef NVIDIA_PLATFORM
#include "cublas_v2.h"
#include "cuda_runtime.h"
#include "cudnn.h"
#endif

#ifdef AMD_PLATFORM
#define __HIP_PLATFORM_AMD__
#include "hip/hip_runtime.h"
#include "rocblas/rocblas.h"
#include "miopen/miopen.h"
#endif

#ifdef INTEL_PLATFORM
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_sycl.hpp"
// #include "oneapi/mkl/rng.hpp"
// #include "oneapi/mkl/blas.hpp"
// #include "oneapi/mkl.hpp"
#endif

#ifdef VAST_PLATFORM
#include "vaccrt_mem_management.h"
#include "vaccrt_sdk.h"
#include "vnnl.h"
#include "vnnl.hpp"
#endif

namespace xhcl {
void stream_attr_sycl_init(xhcl::device &device, void* sycl_queue_t[]);
void stream_attr_cuda_init(void* sycl_queue_t[]);
void stream_attr_rocm_init(void* sycl_queue_t[]);
void stream_attr_sycl_release(xhcl::device &device, void* sycl_queue_t[]);
void stream_attr_cuda_release(void* sycl_queue_t[]);
void stream_attr_rocm_release(void* sycl_queue_t[]);
}  // namespace xhcl

#endif  // __HANDLE_IMPL_HPP__

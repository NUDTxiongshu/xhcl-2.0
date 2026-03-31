#ifndef __OPS_GEMM_WRAPPER_CPP__
#define __OPS_GEMM_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_gemm_impl.hpp"
#endif
#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_gemm_tensorcuda_gemm_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_GEMM_WRAPPER_CPP__

#ifndef __OPS_IAMAX_WRAPPER_CPP__
#define __OPS_IAMAX_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_iamax_impl.hpp"
#endif
#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// xhcl::ops::cuda_reduceadd_tensor reduceadd_final_impl;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_REDUCEADD_WRAPPER_CPP__

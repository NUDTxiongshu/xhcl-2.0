#ifndef __OPS_NORMALIZATION_WRAPPER_CPP__
#define __OPS_NORMALIZATION_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_normalization_impl.hpp"
#endif
#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// xhcl::ops::cuda_mean_tensor mean_final_impl;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_MEAN_WRAPPER_CPP__

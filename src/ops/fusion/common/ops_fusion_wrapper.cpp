#ifndef __OPS_FUSION_WRAPPER_CPP__
#define __OPS_FUSION_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_fusion_impl.hpp"
#endif
#include "sycl_fusion_impl.hpp"


namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_mean_tensor mean_final_impl;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_FUSION_WRAPPER_CPP__

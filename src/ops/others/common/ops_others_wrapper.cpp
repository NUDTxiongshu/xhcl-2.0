#ifndef __OPS_OTHERS_WRAPPER_CPP__
#define __OPS_OTHERS_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_others_impl.hpp"
#endif
#include "sycl_others_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_others_tensorcuda_others_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_OTHERS_WRAPPER_CPP__

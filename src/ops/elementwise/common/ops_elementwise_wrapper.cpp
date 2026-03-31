#ifndef __OPS_ELEMENTWISE_WRAPPER_CPP__
#define __OPS_ELEMENTWISE_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_elementwise_impl.hpp"
#endif
#include "sycl_elementwise_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_elementwise_tensorcuda_elementwise_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_ELEMENTWISE_WRAPPER_CPP__

#ifndef __OPS_SOFTMAX_WRAPPER_CPP__
#define __OPS_SOFTMAX_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_softmax_impl.hpp"
#endif
#include "sycl_softmax_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_softmax_tensorcuda_softmax_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_SOFTMAX_WRAPPER_CPP__

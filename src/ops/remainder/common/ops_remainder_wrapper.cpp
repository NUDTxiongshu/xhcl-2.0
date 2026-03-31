#ifndef __OPS_REMAINDER_WRAPPER_CPP__
#define __OPS_REMAINDER_WRAPPER_CPP__

#ifdef NVIDIA
#include "cuda_remainder_impl.hpp"
#endif
#include "sycl_remainder_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_remainder_tensorcuda_remainder_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_REMAINDER_WRAPPER_CPP__

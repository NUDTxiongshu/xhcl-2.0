#ifndef __OPS_SCAL_WRAPPER_CPP__
#define __OPS_SCAL_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_scal_impl.hpp"
#endif
#include "sycl_scal_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_scal_tensorcuda_scal_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_SCAL_WRAPPER_CPP__

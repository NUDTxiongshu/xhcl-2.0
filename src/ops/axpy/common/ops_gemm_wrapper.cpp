#ifndef __OPS_AXPY_WRAPPER_CPP__
#define __OPS_AXPY_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_axpy_impl.hpp"
#endif
#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_axpy_tensorcuda_axpy_impl_wrapper;

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_AXPY_WRAPPER_CPP__

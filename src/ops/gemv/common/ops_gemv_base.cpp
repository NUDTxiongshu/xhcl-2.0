#ifndef __OPS_GEMV_BASE_CPP__
#define __OPS_GEMV_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_gemv_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_gemv_impl.hpp"
#endif

#ifdef INTEL_PLATFORM
#include "oneapi_gemv_impl.hpp"
#endif

#include "sycl_gemv_impl.hpp"

namespace xhcl {
namespace ops {

gemv::gemv(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &x_tensor,
           xhcl::tensor &A_tensor, xhcl::tensor &y_tensor)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _A_tensor(A_tensor),
      _x_tensor(x_tensor),
      _y_tensor(y_tensor),
      _runway(runway) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<gemv_factor>::create("gemv");
      break;
    default:
      throw unimplemented("xhcl", "gemv", "gemv not support method!");
      break;
  }
}

void gemv::run() {
  _func_impl.value()->impl(_handle, _x_tensor, _A_tensor, _y_tensor);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_GEMV_BASE_CPP__

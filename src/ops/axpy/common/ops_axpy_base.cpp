#ifndef _OPS_AXPY_FACTOR_CPP_
#define _OPS_AXPY_FACTOR_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_axpy_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_axpy_impl.hpp"
#endif

#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {

axpy::axpy(xhcl::handle &handle, xhcl::op_t runway, int n, void *alpha,
           xhcl::tensor &x, int incx, xhcl::tensor &y, int incy)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _n(n),
      _alpha(alpha),
      _x(x),
      _incx(incx),
      _y(y),
      _incy(incy) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<axpy_factor>::create("axpy");
      break;
    default:
      throw unimplemented("xhcl", "axpy", ": unsupport runway!");
      break;
  }
}

void axpy::run() {
  _func_impl.value()->impl(_handle, _n, _alpha, _x, _incx, _y, _incy);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_AXPY_FACTOR_CPP_

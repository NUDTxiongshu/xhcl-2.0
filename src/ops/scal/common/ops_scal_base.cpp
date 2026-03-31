#ifndef _OPS_SCAL_FACTOR_CPP_
#define _OPS_SCAL_FACTOR_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_scal_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_scal_impl.hpp"
#endif

#include "sycl_scal_impl.hpp"

namespace xhcl {
namespace ops {

scal::scal(xhcl::handle &handle, xhcl::op_t runway, int n, void *alpha,
           xhcl::tensor &x, int incx)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _n(n),
      _alpha(alpha),
      _x(x),
      _incx(incx) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<scal_factor>::create("scal");
      break;
    default:
      throw unimplemented("xhcl", "scal", ": unsupport runway!");
      break;
  }
}

void scal::run() { _func_impl.value()->impl(_handle, _n, _alpha, _x, _incx); }

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_SCAL_FACTOR_CPP_

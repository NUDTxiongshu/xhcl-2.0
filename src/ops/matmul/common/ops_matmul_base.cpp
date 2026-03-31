#ifndef __OPS_MATMUL_BASE_CPP__
#define __OPS_MATMUL_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_matmul_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_matmul_impl.hpp"
#endif

#include "sycl_matmul_impl.hpp"

namespace xhcl {
namespace ops {
// Important!!!
// used for impl choice;
// not impl now
// xhcl::ops::cuda_matmul_tensorcuda_matmul_impl_wrapper;

matmul::matmul(xhcl::handle &handle, xhcl::tensor &tensor_l,
               xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
               xhcl::op_t runway, void *alpha0, void *alpha1, void *beta)
    : _handle(handle),
      _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _runway(runway),
      _tensor_l(tensor_l),
      _tensor_r(tensor_r),
      _tensor_out(tensor_out),
      _alpha0(alpha0),
      _alpha1(alpha1),
      _beta(beta) {
  switch (runway) {
    case xhcl::op_t::gemm_align:
      _func_impl = factor<matmul_factor>::create("matmul");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void matmul::run() {
  _func_impl.value()->impl(_handle, _tensor_l, _tensor_r, _tensor_out, _alpha0,
                           _alpha1, _beta);
}

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_MATMUL_BASE_CPP__

#ifndef __OPS_GEMM_BASE_CPP__
#define __OPS_GEMM_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_gemm_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_gemm_impl.hpp"
#endif

#ifdef INTEL_PLATFORM
#include "oneapi_gemm_impl.hpp"
#endif

#ifdef VAST_PLATFORM
#include "vuca_gemm_impl.hpp"
#endif

#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace ops {
// static void gemm_(xhcl::handle &handle, xhcl::tensor &tensor_l,
//                   xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
//                   xhcl::op_t runway, void *alpha0, void *alpha1,
//                   void *beta) {
//   // used for platform select
//   auto device = handle.getDevice().getDeviceType();
//   // cuda not impl now
//   // xhcl::ops::gemm_impl *gemm_wrapper_impl = &cuda_gemm_impl_wrapper;
//   // if (device != xhcl::device_type::NVIDIA_gpu) {
//   xhcl::ops::gemm_impl *gemm_wrapper_impl = &sycl_gemm_impl_wrapper;
//   //}
//   switch (runway) {
//     case xhcl::op_t::gemm_align:
//       gemm_wrapper_impl->gemm_base(handle, tensor_l, tensor_r, tensor_out,
//                                    alpha0, alpha1, beta);
//       break;
//     default:
//       printf("unsupport type!\n");
//   }
//   return;
// }

gemm::gemm(xhcl::handle &handle, xhcl::tensor &tensor_l, xhcl::tensor &tensor_r,
           xhcl::tensor &tensor_out, xhcl::op_t runway, void *alpha, void *beta)
    : _handle(handle),
      _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _runway(runway),
      _tensor_l(tensor_l),
      _tensor_r(tensor_r),
      _tensor_out(tensor_out),
      _alpha(alpha),
      _beta(beta) {
  switch (runway) {
    case xhcl::op_t::gemm_align:
      // gemm_wrapper_impl->gemm_base(handle, tensor_l, tensor_r, tensor_out,
      //                              alpha0, alpha1, beta);
      _func_impl = factor<gemm_factor>::create("gemm");
      break;
    default:
      printf("unsupport type!\n");
      break;
  }
}

void gemm::run() {
  _func_impl.value()->impl(_handle, _tensor_l, _tensor_r, _tensor_out, _alpha,
                           _beta);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_GEMM_BASE_CPP__

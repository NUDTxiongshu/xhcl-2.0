#ifndef _OPS_ACTIVATION_FACTOR_CPP_
#define _OPS_ACTIVATION_FACTOR_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_activation_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_activation_impl.hpp"
#endif

#ifdef INTEL_PLATFORM
#include "oneapi_activation_impl.hpp"
#endif

#include "sycl_activation_impl.hpp"

namespace xhcl {
namespace ops {

activation::activation(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                       void *alpha, void *beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _src_tensor(src_tensor),
      _dst_tensor(dst_tensor),
      _alpha(alpha),
      _beta(beta) {
  switch (runway) {
    case xhcl::op_t::relu:
      _func_impl = factor<activation_factor>::create("relu");
      break;
    case xhcl::op_t::gelu:
      _func_impl = factor<activation_factor>::create("gelu");
      break;
    case xhcl::op_t::tanh:
      _func_impl = factor<activation_factor>::create("tanh");
      break;
    case xhcl::op_t::silu:
      _func_impl = factor<activation_factor>::create("silu");
      break;
    case xhcl::op_t::sigmoid:
      _func_impl = factor<activation_factor>::create("sigmoid");
      break;
    default:
      printf("not support now!\n");
      break;
  }
}

void activation::run() {
  _func_impl.value()->impl(_handle, _runway, _src_tensor, _dst_tensor, _alpha,
                           _beta);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_ACTIVATION_FACTOR_CPP_

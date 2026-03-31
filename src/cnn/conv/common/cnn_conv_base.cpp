#ifndef __CNN_CONV_BASE_CPP__
#define __CNN_CONV_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_conv_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_conv_impl.hpp"
#endif

#include "sycl_conv_impl.hpp"


namespace xhcl {
namespace cnn {
// used for impl choice;

// static void convolution_forward(xhcl::handle &handle, xhcl::tensor
// &input,
//                                 xhcl::tensor &filter,
//                                 xhcl::tensor &output,
//                                 xhcl::cnn::conv_params &params,
//                                 xhcl::op_t runway, void *alpha, void
//                                 *beta) {
//   // used for platform select
//   auto device = handle.getDevice().getDeviceType();
//   xhcl::cnn::conv_impl *conv_wrapper_impl = &sycl_conv_impl_wrapper;

//   switch (runway) {
//     case xhcl::op_t::direct_conv:
//       conv_wrapper_impl->direct_conv(handle, input, filter, output, params,
//                                      alpha, beta);
//       break;
//     case xhcl::op_t::implicit_gemm:
//       conv_wrapper_impl->implicit_gemm(handle, input, filter, output, params,
//                                        alpha, beta);
//       break;
//     default:
//       printf("unsupport type!\n");
//   }
//   return;
// }

convolution::convolution(xhcl::handle &handle, xhcl::tensor &input,
                         xhcl::tensor &filter, xhcl::tensor &output,
                         xhcl::op_t runway,
                         xhcl::cnn::conv_params &params, void *alpha,
                         void *beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input(input),
      _filter(filter),
      _output(output),
      _params(params),
      _alpha(alpha),
      _beta(beta) {
  DEBUG("convolution 构造!\n");
  switch (runway) {
    case xhcl::op_t::direct_conv:
      // conv_wrapper_impl->direct_conv(handle, input, filter, output, params,
      //                                alpha, beta);
      _func_impl =
          factor<convolution_factor>::create("direct_conv");
      break;
    case xhcl::op_t::implicit_gemm:
      // conv_wrapper_impl->implicit_gemm(handle, input, filter, output, params,
      //                                  alpha, beta);
      _func_impl =
          factor<convolution_factor>::create("implicit_gemm");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void convolution::run() {
  _func_impl.value()->impl(_handle, _input, _filter, _output, _params, _alpha,
                           _beta);
}
}  // namespace cnn
}  // namespace xhcl

#endif  // _CNN_CONV_BASE_CPP_

#ifndef __CNN_MAX_POOL_BASE_CPP__
#define __CNN_MAX_POOL_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_max_pool_impl.hpp"
#endif
#include "sycl_max_pool_impl.hpp"

namespace xhcl {
namespace cnn {
// Important!!!
// used for impl choice;
// not impl now

xhcl::dims max_pool2d::getOutputTensor(const xhcl::dims &i_shape,
                                       const xhcl::dims &stride_shape,
                                       const xhcl::dims &k_shape,
                                       xhcl::dims dilation, bool ceil_mode,
                                       xhcl::dims padding) {
  xhcl::dims o_shape(4, 0);
  o_shape[0] = i_shape[0];
  o_shape[1] = i_shape[1];
  if (ceil_mode) {
    o_shape[2] = (i_shape[2] < k_shape[2])
                     ? 1
                     : (i_shape[2] + 2 * padding[2] -
                        dilation[2] * (k_shape[2] - 1) - 1 + stride_shape[2] -
                        1) / stride_shape[2] +
                           1;
    o_shape[3] = (i_shape[3] < k_shape[3])
                     ? 1
                     : (i_shape[3] + 2 * padding[3] -
                        dilation[3] * (k_shape[3] - 1) - 1 + stride_shape[3] -
                        1) / stride_shape[3] +
                           1;
  } else {
    o_shape[2] = (i_shape[2] < k_shape[2]) ? 1
                                           : (i_shape[2] + 2 * padding[2] -
                                              dilation[2] * (k_shape[2] - 1) -
                                              1) / stride_shape[2] +
                                                 1;
    o_shape[3] = (i_shape[3] < k_shape[3]) ? 1
                                           : (i_shape[3] + 2 * padding[3] -
                                              dilation[3] * (k_shape[3] - 1) -
                                              1) / stride_shape[3] +
                                                 1;
  }

  return o_shape;
}

// void max_pool_noparams(xhcl::handle &handle, xhcl::op_t runway,
//                        xhcl::tensor &input, xhcl::tensor &output,
//                        void *params_buffer) {
//   // used for platform select
//   auto device = handle.getDevice().getDeviceType();
//   // xhcl::cnn::gemm_impl *gemm_wrapper_impl = &cuda_gemm_impl_wrapper;
//   // if (device != xhcl::device_type::NVIDIA_gpu) {
//   xhcl::dims idims = input.t_desc->dims;
//   int NC = idims[0] * idims[1];
//   xhcl::cnn::max_pool_impl *max_pool_wrapper_impl =
//       &sycl_max_pool_impl_wrapper;
//   //}
//   switch (runway) {
//     case xhcl::op_t::max_pool2d_origin:
//       max_pool_wrapper_impl->max_pool2d_noparams(handle, input, output,
//                                                  params_buffer, NC);
//       break;
//     default:
//       printf("unsupport type!\n");
//   }
//   return;
// }

max_pool2d::max_pool2d(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input, xhcl::tensor &output,
                       xhcl::dims &kernel_size, xhcl::dims &stride,
                       xhcl::dims dilation, bool ceil_mode, xhcl::dims padding)
    : _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _kernel_size(kernel_size),
      _stride(stride),
      _dilation(dilation),
      _ceil_mode(ceil_mode),
      _padding(padding) {
  switch (runway) {
    case xhcl::op_t::max_pool2d_origin:
      _func_impl = factor<maxpool2d_factor>::create("maxpool2d");;
      break;
    default:
      printf("unsupport type!\n");
  }
}

void max_pool2d::run() {
  _func_impl.value()->impl(_handle, _input, _output, _kernel_size, _stride, _dilation,
           _padding);
}
}  // namespace cnn
}  // namespace xhcl

#endif  // __CNN_MAX_POOL_BASE_CPP__

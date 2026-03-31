#ifndef __CNN_MAX_POOL_INDICES_BASE_CPP__
#define __CNN_MAX_POOL_INDICES_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_max_pool_indices_impl.hpp"
#endif
#include "sycl_max_pool_indices_impl.hpp"

namespace xhcl {
namespace cnn {
// Important!!!
// used for impl choice;
// not impl now
xhcl::cnn::sycl_max_pool_indices_tensor sycl_max_pool_indices_impl_wrapper;

xhcl::dims max_pool2d_indices::getOutputTensor(const xhcl::dims &i_shape,
                                               const xhcl::dims &stride_shape,
                                               const xhcl::dims &k_shape,
                                               xhcl::dims dilation,
                                               bool ceil_mode,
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

void max_pool_indices(xhcl::handle &handle, xhcl::op_t runway,
                      xhcl::tensor &input, xhcl::tensor &output,
                      xhcl::tensor &output_indices, xhcl::dims kernel_size,
                      xhcl::dims stride, xhcl::dims dilation,
                      xhcl::dims &padding) {
  // used for platform select
  auto device = handle.getDevice().getDeviceType();
  // xhcl::cnn::gemm_impl *gemm_wrapper_impl = &cuda_gemm_impl_wrapper;
  // if (device != xhcl::device_type::NVIDIA_gpu) {
  xhcl::cnn::max_pool_indices_impl *max_pool_indices_wrapper_impl =
      &sycl_max_pool_indices_impl_wrapper;
  //}
  switch (runway) {
    case xhcl::op_t::max_pool2d_indices:
      max_pool_indices_wrapper_impl->max_pool2d_indices(
          handle, input, output, output_indices, kernel_size, stride, dilation,
          padding);
      break;
    default:
      printf("unsupport type!\n");
  }
  return;
}

max_pool2d_indices::max_pool2d_indices(
    xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
    xhcl::tensor &output, xhcl::tensor &output_indices, xhcl::dims &kernel_size,
    xhcl::dims &stride, xhcl::dims dilation, bool ceil_mode, xhcl::dims padding)
    : _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _output_indices(output_indices),
      _kernel_size(kernel_size),
      _stride(stride),
      _dilation(dilation),
      _ceil_mode(ceil_mode),
      _padding(padding) {}

void max_pool2d_indices::run() {
  max_pool_indices(_handle, _runway, _input, _output, _output_indices,
                   _kernel_size, _stride, _dilation, _padding);
}
}  // namespace cnn
}  // namespace xhcl

#endif  // __CNN_MAX_POOL_INDICES_BASE_CPP__

#ifndef __CNN_AVERAGE_POOL_BASE_CPP__
#define __CNN_AVERAGE_POOL_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_average_pool_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_average_pool_impl.hpp"
#endif

#include "sycl_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

xhcl::dims avg_pool2d::getOutputTensor(const xhcl::dims &i_shape,
                                          const xhcl::dims &stride_shape,
                                          const xhcl::dims &k_shape,
                                          xhcl::dims padding) {
  xhcl::dims o_shape(4, 0);
  o_shape[0] = i_shape[0];
  o_shape[1] = i_shape[1];
  o_shape[2] =
      (i_shape[2] < k_shape[2])
          ? 1
          : (i_shape[2] + 2 * padding[2] - k_shape[2]) / stride_shape[2] + 1;
  o_shape[3] =
      (i_shape[3] < k_shape[3])
          ? 1
          : (i_shape[3] + 2 * padding[3] - k_shape[3]) / stride_shape[3] + 1;
  return o_shape;
}


avg_pool2d::avg_pool2d(xhcl::handle &handle, xhcl::op_t runway,
                       xhcl::tensor &input, xhcl::tensor &output,
                       xhcl::dims &kernel_size, xhcl::dims &stride,
                       xhcl::dims padding)
    : _handle(handle),
      _runway(runway),
      _input(input),
      _output(output),
      _kernel_size(kernel_size),
      _stride(stride),
      _padding(padding) {
  switch (runway) {
    case xhcl::op_t::avg_pool2d:
      _func_impl = factor<avgpool2d_factor>::create("avgpool2d");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void avg_pool2d::run() {
  _func_impl.value()->impl(_handle, _input, _output, _kernel_size, _stride,
                           _padding);
}
}  // namespace cnn
}  // namespace xhcl

#endif  // __CNN_AVERAGE_POOL_BASE_CPP__

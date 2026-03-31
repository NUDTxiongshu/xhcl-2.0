#ifndef __CUDA_AVERAGE_POOL_IMPL_CPP__
#define __CUDA_AVERAGE_POOL_IMPL_CPP__

#include "cuda_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

void xhcl::cnn::avgpool2d_cuda::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims padding) {
  int pool_height = kernel_size[2];
  int pool_width = kernel_size[3];
  int stride_y = stride[2];
  int stride_x = stride[3];
  int padding_y = padding[2];
  int padding_x = padding[3];

  auto cudnn =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
  // Create tensor descriptors
  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  cudnnTensorDescriptor_t *input_descriptor = cudnn_desc_create(input);
  cudnnTensorDescriptor_t *output_descriptor = cudnn_desc_create(output);

  // Set pooling descriptor for average pooling
  cudnnPoolingDescriptor_t pooling_descriptor;
  cudnnCreatePoolingDescriptor(&pooling_descriptor);
  cudnnSetPooling2dDescriptor(pooling_descriptor,
                              CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
                              CUDNN_PROPAGATE_NAN, pool_height, pool_width,
                              padding_y, padding_x, stride_y, stride_x);

  // Perform pooling
  float alpha = 1.0f;
  float beta = 0.0f;
  cudnnPoolingForward(*cudnn, pooling_descriptor, &alpha, *input_descriptor,
                      d_input, &beta, *output_descriptor, d_output);
  // Cleanup
  cudnnDestroyPoolingDescriptor(pooling_descriptor);

  (cudnnDestroyTensorDescriptor(*input_descriptor));
  (cudnnDestroyTensorDescriptor(*output_descriptor));
  delete input_descriptor;
  delete output_descriptor;
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_AVERAGE_POOL_IMPL_CPP__

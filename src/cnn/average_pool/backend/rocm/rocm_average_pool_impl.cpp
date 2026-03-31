#ifndef __ROCM_AVERAGE_POOL_IMPL_CPP__
#define __ROCM_AVERAGE_POOL_IMPL_CPP__

#include "rocm_average_pool_impl.hpp"

namespace xhcl {
namespace cnn {

void xhcl::cnn::avgpool2d_rocm::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims padding) {
  int pool_height = kernel_size[2];
  int pool_width = kernel_size[3];
  int stride_y = stride[2];
  int stride_x = stride[3];
  int padding_y = padding[2];
  int padding_x = padding[3];

  auto miopen =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);
  // Create tensor descriptors
  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  miopenTensorDescriptor_t *input_descriptor = miopen_desc_create(input);
  miopenTensorDescriptor_t *output_descriptor = miopen_desc_create(output);

  // Set pooling descriptor for average pooling
  miopenPoolingDescriptor_t pooling_descriptor;
  miopenCreatePoolingDescriptor(&pooling_descriptor);
  miopenSet2dPoolingDescriptor(pooling_descriptor,
                              miopenPoolingAverageInclusive,
                              pool_height, pool_width,
                              padding_y, padding_x, stride_y, stride_x);

  // Perform pooling
  float alpha = 1.0f;
  float beta = 0.0f;
  miopenPoolingForward(*miopen, pooling_descriptor, &alpha, *input_descriptor,
                      d_input, &beta, *output_descriptor, d_output, false, nullptr, 0);
  // Cleanup
  miopenDestroyPoolingDescriptor(pooling_descriptor);

  (miopenDestroyTensorDescriptor(*input_descriptor));
  (miopenDestroyTensorDescriptor(*output_descriptor));
  delete input_descriptor;
  delete output_descriptor;
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __ROCM_AVERAGE_POOL_IMPL_CPP__

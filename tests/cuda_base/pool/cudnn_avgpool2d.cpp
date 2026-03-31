#include "cuda_base.hpp"

namespace cuda_base {

template void average_pool2d(float* input, float* output, xhcl::dims i_shape,
                             xhcl::dims k_shape, xhcl::dims s_shape,
                             int padding_y, int padding_x);
template void average_pool2d(half* input, half* output, xhcl::dims i_shape,
                             xhcl::dims k_shape, xhcl::dims s_shape,
                             int padding_y, int padding_x);
template void average_pool2d(int8_t* input, int8_t* output,
                             xhcl::dims i_shape, xhcl::dims k_shape,
                             xhcl::dims s_shape, int padding_y,
                             int padding_x);
template void average_pool2d(xhcl::bfloat16* input,
                             xhcl::bfloat16* output, xhcl::dims i_shape,
                             xhcl::dims k_shape, xhcl::dims s_shape,
                             int padding_y, int padding_x);

template <typename T>
void average_pool2d(T* input, T* output, xhcl::dims i_shape,
                    xhcl::dims k_shape, xhcl::dims s_shape, int padding_y,
                    int padding_x) {
  int batch = i_shape[0];
  int channels = i_shape[1];
  int height = i_shape[2];
  int width = i_shape[3];
  int pool_height = k_shape[2];
  int pool_width = k_shape[3];
  int stride_y = s_shape[2];
  int stride_x = s_shape[3];
  int i_size = 1;
  int o_size = 1;
  int out_height = (height + 2 * padding_y - pool_height) / stride_y + 1;
  int out_width = (width + 2 * padding_x - pool_width) / stride_x + 1;
  xhcl::dims o_shape(4, 0);
  o_shape[0] = i_shape[0];
  o_shape[1] = i_shape[1];
  o_shape[2] = out_height;
  o_shape[3] = out_width;
  for (int i = 0; i < i_shape.size(); i++) {
    i_size *= i_shape[i];
    o_size *= o_shape[i];
  }
  cudnnDataType_t input_type = CUDNN_DATA_FLOAT;
  if (std::is_same_v<half, T>) {
    input_type = CUDNN_DATA_HALF;
  } else if (std::is_same_v<int8_t, T>) {
    input_type = CUDNN_DATA_INT8;
  }
  // else if (std::is_same_v<xhcl::bfloat16, T>) {
  //   input_type = CUDNN_DATA_BFLOAT16;
  // }
  cudnnHandle_t handle;
  CUDNN_CALL(cudnnCreate(&handle));
  // Create tensor descriptors
  cudnnTensorDescriptor_t input_descriptor, output_descriptor;

  CUDNN_CALL(cudnnCreateTensorDescriptor(&input_descriptor));
  // Set tensor descriptor for input
  CUDNN_CALL(cudnnSetTensor4dDescriptor(input_descriptor, CUDNN_TENSOR_NCHW,
                                        input_type, batch, channels, height,
                                        width));

  T *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, i_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, o_size * sizeof(T)));
  CUDA_CALL(
      cudaMemcpy(d_input, input, i_size * sizeof(T), cudaMemcpyHostToDevice));

  // Calculate output dimensions

  // Set tensor descriptor for output
  CUDNN_CALL(cudnnCreateTensorDescriptor(&output_descriptor));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(output_descriptor, CUDNN_TENSOR_NCHW,
                                        input_type, batch, channels, out_height,
                                        out_width));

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
  cudnnPoolingForward(handle, pooling_descriptor, &alpha, input_descriptor,
                      d_input, &beta, output_descriptor, d_output);
  // Cleanup
  cudnnDestroyPoolingDescriptor(pooling_descriptor);

  CUDA_CALL(
      cudaMemcpy(output, d_output, o_size * sizeof(T), cudaMemcpyDeviceToHost));

  CUDNN_CALL(cudnnDestroyTensorDescriptor(input_descriptor));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(output_descriptor));
  CUDNN_CALL(cudnnDestroy(handle));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
}

}  // namespace cuda_base

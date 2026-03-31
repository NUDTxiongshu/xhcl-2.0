#include "cuda_base.hpp"

namespace cuda_base {

template void copy_test(float* input, float* output, size_t total_size,
                        bool is_int);
template void copy_test(half* input, half* output, size_t total_size,
                        bool is_int);
template void copy_test(int* input, int* output, size_t total_size,
                        bool is_int);

template <typename T>
void copy_test(T* input, T* output, size_t total_size, bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (is_int) {
    cudnn_data_type = CUDNN_DATA_INT32;
  } else if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  CUDA_CALL(cudaMemcpy(d_input, input, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_output, d_input, total_size * sizeof(T),
                       cudaMemcpyDeviceToDevice));
  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
}

}  // namespace cuda_base

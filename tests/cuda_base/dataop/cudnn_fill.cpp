#include "cuda_base.hpp"

namespace cuda_base {

template void fill_test(float* input, size_t total_size, const void* value,
                        bool is_int);
template void fill_test(int* input, size_t total_size, const void* value,
                        bool is_int);
template void fill_test(bool* input, size_t total_size, const void* value,
                        bool is_int);

template <typename T>
void fill_test(T* input, size_t total_size, const void* value, bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (is_int) {
    cudnn_data_type = CUDNN_DATA_INT32;
  } else if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  void* d_input;
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(T)));

  CUDNN_CALL(cudnnSetTensor(cudnnHandle, inputDesc, d_input, value));

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(input, d_input, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  CUDA_CALL(cudaFree(d_input));
}

}  // namespace cuda_base

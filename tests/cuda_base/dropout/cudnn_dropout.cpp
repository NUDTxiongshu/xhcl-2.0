#include "cuda_base.hpp"

namespace cuda_base {

template void dropout_test(float* input, float* output, size_t total_size,
                           float dropoutRate, bool is_int);
template void dropout_test(half* input, half* output, size_t total_size,
                           float dropoutRate, bool is_int);

template <typename T>
void dropout_test(T* input, T* output, size_t total_size, float dropoutRate,
                  bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  T *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  CUDA_CALL(cudaMemcpy(d_input, input, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));

  // 设置 Dropout 描述符
  cudnnDropoutDescriptor_t dropoutDesc;
  CUDNN_CALL(cudnnCreateDropoutDescriptor(&dropoutDesc));
  void* states = nullptr;  // 用于存储 Dropout 状态
  size_t stateSize = 0;
  // // 计算所需的状态大小并分配内存
  CUDNN_CALL(cudnnDropoutGetStatesSize(cudnnHandle, &stateSize));
  CUDA_CALL(cudaMalloc(&states, stateSize));

  // 假设使用 50% 的 Dropout 概率
  CUDNN_CALL(cudnnSetDropoutDescriptor(dropoutDesc, cudnnHandle, dropoutRate,
                                       states, stateSize, 1));

  void* ReserveStates = nullptr;  // 用于存储 Dropout 状态
  size_t ReserveStateSize = 0;
  CUDNN_CALL(cudnnDropoutGetReserveSpaceSize(inputDesc, &ReserveStateSize));
  CUDA_CALL(cudaMalloc(&ReserveStates, ReserveStateSize));

  // 执行 Dropout 前向操作
  CUDNN_CALL(cudnnDropoutForward(cudnnHandle, dropoutDesc, inputDesc, d_input,
                                 outputDesc, d_output, ReserveStates,
                                 ReserveStateSize));

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyDropoutDescriptor(dropoutDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
}

}  // namespace cuda_base

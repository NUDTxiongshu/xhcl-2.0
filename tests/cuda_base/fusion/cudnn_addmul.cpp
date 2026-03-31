#include "cuda_base.hpp"

namespace cuda_base {

template void fusion_addcmul_test(float* input0, float* input1, float* input2,
                                  float* output, float value, size_t total_size,
                                  bool is_int);
template void fusion_addcmul_test(half* input0, half* input1, half* input2,
                                  half* output, float value, size_t total_size,
                                  bool is_int);

template <typename T>
void fusion_addcmul_test(T* input0, T* input1, T* input2, T* output,
                         float value, size_t total_size, bool is_int) {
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

  T *d_input0, *d_input1, *d_input2, *d_output_t, *d_output;
  CUDA_CALL(cudaMalloc(&d_input0, total_size * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input0, input0, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input1, total_size * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input1, input1, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input2, total_size * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input2, input2, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMalloc(&d_output_t, total_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  // 激活函数描述符
  cudnnOpTensorDescriptor_t elementwiseDesc1;
  cudnnOpTensorDescriptor_t elementwiseDesc2;
  cudnnOpTensorOp_t cudnn_elementwise_mode1;
  cudnnOpTensorOp_t cudnn_elementwise_mode2;

  cudnn_elementwise_mode1 = CUDNN_OP_TENSOR_MUL;
  cudnn_elementwise_mode2 = CUDNN_OP_TENSOR_ADD;

  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc1));
  CUDNN_CALL(
      cudnnSetOpTensorDescriptor(elementwiseDesc1, cudnn_elementwise_mode1,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN));
  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc2));
  CUDNN_CALL(
      cudnnSetOpTensorDescriptor(elementwiseDesc2, cudnn_elementwise_mode2,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN));

  float alpha1 = 1.0f;  // 用于计算平均值
  float alpha2 = 1.0f;
  const float beta = 0.0f;
  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc1,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           inputDesc, d_input1,  // 第一个输入张量和描述符
                           &alpha2,              // 缩放因子 alpha
                           inputDesc, d_input2,  // 第二个输入张量和描述符
                           &beta,                // 缩放因子 bera
                           outputDesc, d_output_t));  // 输出张量和描述符

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc2,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           inputDesc, d_input0,  // 第一个输入张量和描述符
                           &alpha2,              // 缩放因子 alpha
                           outputDesc, d_output_t,  // 第二个输入张量和描述符
                           &beta,                 // 缩放因子 bera
                           outputDesc, d_output));  // 输出张量和描述符

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDA_CALL(cudaFree(d_input0));
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input2));
  CUDA_CALL(cudaFree(d_output_t));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc1));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc2));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
}

}  // namespace cuda_base

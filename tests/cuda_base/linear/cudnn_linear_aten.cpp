#include "cuda_base.hpp"

namespace cuda_base {
template void linear_aten_test(std::vector<float> &input,
                               std::vector<float> &output,
                               std::vector<float> &weight,
                               std::vector<float> &bias, bool is_int);
template void linear_aten_test(std::vector<half> &input,
                               std::vector<half> &output,
                               std::vector<half> &weight,
                               std::vector<half> &bias, bool is_int);

template <typename T>
void linear_aten_test(std::vector<T> &input, std::vector<T> &output,
                      std::vector<T> &weight, std::vector<T> &bias,
                      bool is_int) {
  // 创建 cuDNN 和 cuBLAS 句柄
  const size_t inputSize = input.size();
  const size_t outputSize = output.size();
  cudnnHandle_t cudnnHandle;
  cublasHandle_t cublasHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  (cublasCreate(&cublasHandle));

  // 创建张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc, biasDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&biasDesc));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
    cuda_data_type = CUDA_R_16F;
  }

  // 设置张量描述符
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, inputSize, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, outputSize, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(biasDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, outputSize, 1, 1));

  // 分配 GPU 内存
  T *d_input = NULL, *d_output = NULL, *d_weight = NULL, *d_bias = NULL;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(T) * inputSize));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(T) * outputSize));
  CUDA_CALL(cudaMalloc(&d_weight, sizeof(T) * inputSize * outputSize));
  CUDA_CALL(cudaMalloc(&d_bias, sizeof(T) * outputSize));
  if (d_input == NULL) {
    perror("d_input分配空间失败!");
  }
  if (d_output == NULL) {
    perror("d_output分配空间失败!");
  }
  if (d_weight == NULL) {
    perror("d_weight分配空间失败!");
  }
  if (d_bias == NULL) {
    perror("d_bias分配空间失败!");
  }
  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(T) * inputSize,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_weight, weight.data(),
                       sizeof(T) * inputSize * outputSize,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_bias, bias.data(), sizeof(T) * outputSize,
                       cudaMemcpyHostToDevice));

  // 矩阵乘法参数
  const float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, outputSize, 1,
                 inputSize, &alpha, d_weight, cuda_data_type, outputSize,
                 d_input, cuda_data_type, inputSize, &beta, d_output,
                 cuda_data_type, outputSize));

  // (cublasSgemv(cublasHandle, CUBLAS_OP_N, outputSize, inputSize, &alpha,
  //              d_weight, outputSize, d_input, 1, &beta, d_output, 1));

  // // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                            outputDesc, d_output));
  printf("output_size = %d\n", sizeof(T) * outputSize);
  CUDA_CALL(cudaMemcpy(output.data(), d_output, sizeof(T) * outputSize,
                       cudaMemcpyDeviceToHost));
  printf("=================================\n");
  // 将结果复制回主机内存

  // 清理资源
  // CUDA_CALL(cudaFree(d_input));
  // CUDA_CALL(cudaFree(d_output));
  // CUDA_CALL(cudaFree(d_weight));
  // CUDA_CALL(cudaFree(d_bias));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(biasDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
}

}  // namespace cuda_base

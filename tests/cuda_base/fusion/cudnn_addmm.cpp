#include "cuda_base.hpp"

namespace cuda_base {

template void fusion_addmm_test(float* input0, float* input1, float* input2,
                                float* output, float alpha, float beta, int M,
                                int N, int K, bool is_int);
template void fusion_addmm_test(half* input0, half* input1, half* input2,
                                half* output, float alpha, float beta, int M,
                                int N, int K, bool is_int);

template <typename T>
void fusion_addmm_test(T* input0, T* input1, T* input2, T* output, float alpha,
                       float beta, int M, int N, int K, bool is_int) {
  // 创建 cuDNN 和 cuBLAS 句柄
  // const size_t inputSize = input.size();
  // const size_t outputSize = output.size();
  cudnnHandle_t cudnnHandle;
  cublasHandle_t cublasHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  (cublasCreate(&cublasHandle));

  // 创建张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
    cuda_data_type = CUDA_R_16F;
  }

  // 设置张量描述符
  // CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
  //                                       cudnn_data_type, 1, inputSize, 1,
  //                                       1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, M * N, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, M * N, 1, 1));

  // 分配 GPU 内存
  void *d_input0 = NULL, *d_input1 = NULL, *d_input2 = NULL, *d_output = NULL;
  CUDA_CALL(cudaMalloc(&d_input0, sizeof(T) * M * N));
  CUDA_CALL(cudaMalloc(&d_input1, sizeof(T) * M * K));
  CUDA_CALL(cudaMalloc(&d_input2, sizeof(T) * K * N));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(T) * M * N));
  if (d_input0 == NULL) {
    perror("d_input0 分配空间失败!");
  }
  if (d_input1 == NULL) {
    perror("d_input1 分配空间失败!");
  }
  if (d_input2 == NULL) {
    perror("d_input2 分配空间失败!");
  }
  if (d_output == NULL) {
    perror("d_output 分配空间失败!");
  }
  CUDA_CALL(
      cudaMemcpy(d_input0, input0, sizeof(T) * M * N, cudaMemcpyHostToDevice));
  CUDA_CALL(
      cudaMemcpy(d_input1, input1, sizeof(T) * M * K, cudaMemcpyHostToDevice));
  CUDA_CALL(
      cudaMemcpy(d_input2, input2, sizeof(T) * K * N, cudaMemcpyHostToDevice));
  CUDA_CALL(
      cudaMemcpy(d_output, output, sizeof(T) * M * N, cudaMemcpyHostToDevice));

  // 矩阵乘法参数
  const float alpha_t = 1.0f, beta_t = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha_t,
                 d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                 &beta_t, d_output, cuda_data_type, N));

  // (cublasSgemv(cublasHandle, CUBLAS_OP_N, outputSize, inputSize, &alpha,
  //              d_weight, outputSize, d_input, 1, &beta, d_output, 1));

  // // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0, &alpha,
                            outputDesc, d_output));

  CUDA_CALL(cudaMemcpy(output, d_output, sizeof(T) * M * N,
                       cudaMemcpyDeviceToHost));
  // 将结果复制回主机内存

  // 清理资源
  CUDA_CALL(cudaFree(d_input0));
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input2));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
}

}  // namespace cuda_base

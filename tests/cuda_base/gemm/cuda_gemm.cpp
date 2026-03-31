#include "cuda_base.hpp"

namespace cuda_base {
template void gemm_test(std::vector<float> &input, std::vector<float> &output,
                        std::vector<float> &weight, int M, int N, int K, bool is_int);
template void gemm_test(std::vector<half> &input, std::vector<half> &output,
                        std::vector<half> &weight, int M, int N, int K, bool is_int);

template <typename T>
void gemm_test(std::vector<T> &input, std::vector<T> &output,
               std::vector<T> &weight, int M, int N, int K, bool is_int) {
  // 创建cuBLAS 句柄

  cublasHandle_t cublasHandle;
  (cublasCreate(&cublasHandle));

  auto cuda_data_type = CUDA_R_32F;
  if (!is_int && sizeof(T) == 2) {
    cuda_data_type = CUDA_R_16F;
  }

  // 分配 GPU 内存
  T *d_input = NULL, *d_output = NULL, *d_weight = NULL;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(T) * M * K));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(T) * M * N));
  CUDA_CALL(cudaMalloc(&d_weight, sizeof(T) * N * K));
  if (d_input == NULL) {
    perror("d_input分配空间失败!");
  }
  if (d_output == NULL) {
    perror("d_output分配空间失败!");
  }
  if (d_weight == NULL) {
    perror("d_weight分配空间失败!");
  }
  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(T) * M * K,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_weight, weight.data(),
                       sizeof(T) * N * K,
                       cudaMemcpyHostToDevice));

  // 矩阵乘法参数
  const float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, 
                  &alpha, d_weight, cuda_data_type, N,
                 d_input, cuda_data_type, K, &beta, d_output,
                 cuda_data_type, N));

  CUDA_CALL(cudaMemcpy(output.data(), d_output, sizeof(T) * M * N,
                       cudaMemcpyDeviceToHost));
  // 将结果复制回主机内存

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_weight));
  (cublasDestroy(cublasHandle));
}

}  // namespace cuda_base

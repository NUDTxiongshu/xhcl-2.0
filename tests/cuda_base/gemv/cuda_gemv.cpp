#include "cuda_base.hpp"

namespace cuda_base {
template void gemv_test(std::vector<float> &input, std::vector<float> &output,
                        std::vector<float> &weight, bool is_int);
template void gemv_test(std::vector<half> &input, std::vector<half> &output,
                        std::vector<half> &weight, bool is_int);

template <typename T>
void gemv_test(std::vector<T> &input, std::vector<T> &output,
               std::vector<T> &weight, bool is_int) {
  // 创建 cuDNN 和 cuBLAS 句柄
  const size_t inputSize = input.size();
  const size_t outputSize = output.size();

  cublasHandle_t cublasHandle;
  (cublasCreate(&cublasHandle));

  auto cuda_data_type = CUDA_R_32F;
  if (!is_int && sizeof(T) == 2) {
    cuda_data_type = CUDA_R_16F;
  }

  // 分配 GPU 内存
  T *d_input = NULL, *d_output = NULL, *d_weight = NULL;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(T) * inputSize));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(T) * outputSize));
  CUDA_CALL(cudaMalloc(&d_weight, sizeof(T) * inputSize * outputSize));
  if (d_input == NULL) {
    perror("d_input分配空间失败!");
  }
  if (d_output == NULL) {
    perror("d_output分配空间失败!");
  }
  if (d_weight == NULL) {
    perror("d_weight分配空间失败!");
  }
  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(T) * inputSize,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_weight, weight.data(),
                       sizeof(T) * inputSize * outputSize,
                       cudaMemcpyHostToDevice));

  // 矩阵乘法参数
  const float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, outputSize, 1,
                 inputSize, &alpha, d_weight, cuda_data_type, outputSize,
                 d_input, cuda_data_type, inputSize, &beta, d_output,
                 cuda_data_type, outputSize));

  CUDA_CALL(cudaMemcpy(output.data(), d_output, sizeof(T) * outputSize,
                       cudaMemcpyDeviceToHost));
  // 将结果复制回主机内存

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_weight));
  (cublasDestroy(cublasHandle));
}

}  // namespace cuda_base

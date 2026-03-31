#include "cuda_base.hpp"

namespace cuda_base {

void iamax(std::vector<float>& input, std::vector<int>& output_idx) {
  // 创建 cuDNN 和 cuBLAS 句柄
  const size_t inputSize = input.size();
  cublasHandle_t cublasHandle;
  (cublasCreate(&cublasHandle));

  auto cuda_data_type = CUDA_R_32F;

  // 分配 GPU 内存
  float* d_input = NULL;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(float) * inputSize));
  if (d_input == NULL) {
    perror("d_input分配空间失败!");
  }
  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(float) * inputSize,
                       cudaMemcpyHostToDevice));

//   output_idx.resize(1);  // 为索引分配空间

  // 调用 cuBLAS 函数，查找最大值的索引
  cublasStatus_t status =
      cublasIsamax(cublasHandle, inputSize, d_input, 1, &output_idx[0]);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "Error in cublasIsamax!" << std::endl;
    return;
  }

  // 将结果复制回主机内存

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  (cublasDestroy(cublasHandle));
}

}  // namespace cuda_base

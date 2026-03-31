#include "cuda_base.hpp"

namespace cuda_base {

template void remainder_test(float* input0, int64_t* dim0, float* input1,
                             float* input1_rpt, int64_t* dim1, float* output,
                             bool is_int);
template void remainder_test(half* input0, int64_t* dim0, half* input1,
                             half* input1_rpt, int64_t* dim1, half* output,
                             bool is_int);
template void remainder_test(int* input0, int64_t* dim0, int* input1,
                             int* input1_rpt, int64_t* dim1, int* output,
                             bool is_int);

template <typename T>
void remainder_test(T* input0, int64_t* dim0, T* input1, T* input1_rpt,
                    int64_t* dim1, T* output, bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (is_int) {
    cudnn_data_type = CUDNN_DATA_INT32;
  } else if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }

  size_t total_size0 = dim0[0] * dim0[1] * dim0[2] * dim0[3];
  size_t total_size1 = dim1[0] * dim1[1] * dim1[2] * dim1[3];
  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t input0Desc, input1Desc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&input0Desc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(input0Desc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, dim0[0], dim0[1],
                                        dim0[2], dim0[3]));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&input1Desc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(input1Desc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, dim1[0], dim1[1],
                                        dim1[2], dim1[3]));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, dim0[0], dim0[1],
                                        dim0[2], dim0[3]));

  void *d_input0, *d_input1, *d_output;
  void* d_input1_rpt;
  CUDA_CALL(cudaMalloc(&d_input0, total_size0 * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input0, input0, total_size0 * sizeof(T),
                       cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMalloc(&d_input1, total_size1 * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input1, input1, total_size1 * sizeof(T),
                       cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMalloc(&d_output, total_size0 * sizeof(T)));

  CUDA_CALL(cudaMalloc(&d_input1_rpt, total_size1 * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input1_rpt, input1_rpt, total_size1 * sizeof(T),
                       cudaMemcpyHostToDevice));

  std::vector<T> tmp_host0(total_size0, 0.0f);
  std::vector<T> tmp_host1(total_size0, 0.0f);
  void *d_tmp0, *d_tmp1;
  CUDA_CALL(cudaMalloc(&d_tmp0, total_size0 * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_tmp0, tmp_host0.data(), total_size0 * sizeof(T),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_tmp1, total_size0 * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_tmp1, tmp_host1.data(), total_size0 * sizeof(T),
                       cudaMemcpyHostToDevice));

  // 激活函数描述符
  cudnnOpTensorDescriptor_t elementwiseDesc0;
  cudnnOpTensorOp_t cudnn_elementwise_mode0 = CUDNN_OP_TENSOR_MUL;
  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc0));
  CUDNN_CALL(
      cudnnSetOpTensorDescriptor(elementwiseDesc0, cudnn_elementwise_mode0,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN));
  cudnnOpTensorDescriptor_t elementwiseDesc1;
  cudnnOpTensorOp_t cudnn_elementwise_mode1 = CUDNN_OP_TENSOR_ADD;
  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc1));
  CUDNN_CALL(
      cudnnSetOpTensorDescriptor(elementwiseDesc1, cudnn_elementwise_mode1,
                                 CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN));
  float alpha1 = 1.0f;  // 用于计算平均值
  float alpha2 = 1.0f;
  const float beta = 0.0f;

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc0,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           input0Desc, d_input0,  // 第一个输入张量和描述符
                           &alpha2,               // 缩放因子 alpha
                           input1Desc,
                           d_input1_rpt,  // 第二个输入张量和描述符
                           &beta,         // 缩放因子 bera
                           outputDesc, d_tmp0));  // 输出张量和描述符

  CUDA_CALL(cudaMemcpy(tmp_host0.data(), d_tmp0, total_size0 * sizeof(T),
                       cudaMemcpyDeviceToHost));
  T tmp;
  int tmp_int;
  for (int i = 0; i < tmp_host0.size(); i++) {
    tmp_int = std::floor(static_cast<float>(tmp_host0[i]));
    tmp = static_cast<float>(tmp_host0[i]) - tmp_int;
    double tmp_remain = 1.0f - static_cast<float>(tmp);
    if (tmp_remain < 1e-8) {
      tmp_int++;
    }
    tmp_host0[i] = (static_cast<float>(tmp_int)) * static_cast<float>(-1.0f);
  }

  CUDA_CALL(cudaMemcpy(d_tmp0, tmp_host0.data(), total_size0 * sizeof(T),
                       cudaMemcpyHostToDevice));

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc0,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           outputDesc, d_tmp0,  // 第一个输入张量和描述符
                           &alpha2,             // 缩放因子 alpha
                           input1Desc, d_input1,  // 第二个输入张量和描述符
                           &beta,                 // 缩放因子 bera
                           outputDesc, d_tmp1));  // 输出张量和描述符

  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc1,  // 操作类型
                           &alpha1,           // 缩放因子 alpha
                           input0Desc, d_input0,  // 第一个输入张量和描述符
                           &alpha2,               // 缩放因子 alpha
                           outputDesc, d_tmp1,  // 第二个输入张量和描述符
                           &beta,               // 缩放因子 bera
                           outputDesc, d_output));  // 输出张量和描述符

  CUDA_CALL(cudaMemcpy(output, d_output, total_size0 * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDA_CALL(cudaFree(d_input0));
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input1_rpt));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_tmp0));
  CUDA_CALL(cudaFree(d_tmp1));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc0));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc1));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(input0Desc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(input1Desc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
}

}  // namespace cuda_base

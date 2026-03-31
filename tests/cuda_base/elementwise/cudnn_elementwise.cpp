#include "cuda_base.hpp"

namespace cuda_base {

template void elementwise_test(float* input_l, float* input_r, float* output,
                               size_t total_size, xhcl::op_t mode,
                               bool is_int);
template void elementwise_test(half* input_l, half* input_r, half* output,
                               size_t total_size, xhcl::op_t mode,
                               bool is_int);
template void elementwise_test(int8_t* input_l, int8_t* input_r, int8_t* output,
                               size_t total_size, xhcl::op_t mode,
                               bool is_int);
template void elementwise_test(xhcl::bfloat16* input_l,
                               xhcl::bfloat16* input_r,
                               xhcl::bfloat16* output, size_t total_size,
                               xhcl::op_t mode, bool is_int);

template <typename T>
void elementwise_test(T* input_l, T* input_r, T* output, size_t total_size,
                      xhcl::op_t mode, bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (std::is_same_v<half, T>) {
    cudnn_data_type = CUDNN_DATA_HALF;
  } else if (std::is_same_v<int8_t, T>) {
    cudnn_data_type = CUDNN_DATA_INT8;
  }
  // else if (std::is_same_v<xhcl::bfloat16, T>) {
  //   cudnn_data_type = CUDNN_DATA_BFLOAT16;
  // }

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, 1, 1, total_size));

  T *d_input_l, *d_input_r, *d_output;
  CUDA_CALL(cudaMalloc(&d_input_l, total_size * sizeof(T)));
  CUDA_CALL(cudaMemcpy(d_input_l, input_l, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  // 激活函数描述符
  cudnnOpTensorDescriptor_t elementwiseDesc;
  cudnnOpTensorOp_t cudnn_elementwise_mode;
  switch (mode) {
    case xhcl::op_t::add:
      cudnn_elementwise_mode = CUDNN_OP_TENSOR_ADD;
      CUDA_CALL(cudaMalloc(&d_input_r, total_size * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r, total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    case xhcl::op_t::mul:
      cudnn_elementwise_mode = CUDNN_OP_TENSOR_MUL;
      CUDA_CALL(cudaMalloc(&d_input_r, total_size * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r, total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    case xhcl::op_t::minimum:
      cudnn_elementwise_mode = CUDNN_OP_TENSOR_MIN;
      CUDA_CALL(cudaMalloc(&d_input_r, total_size * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r, total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    case xhcl::op_t::maximum:
      cudnn_elementwise_mode = CUDNN_OP_TENSOR_MAX;
      CUDA_CALL(cudaMalloc(&d_input_r, total_size * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r, total_size * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    case xhcl::op_t::sqrt:
      cudnn_elementwise_mode = CUDNN_OP_TENSOR_SQRT;
      CUDA_CALL(cudaMalloc(&d_input_r, 1 * sizeof(T)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r, 1 * sizeof(T),
                           cudaMemcpyHostToDevice));
      break;
    default:
      printf("not support cudnnOpTensor mode!\n");
      return;
  }

  CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwiseDesc));
  CUDNN_CALL(cudnnSetOpTensorDescriptor(elementwiseDesc, cudnn_elementwise_mode,
                                        CUDNN_DATA_FLOAT,
                                        CUDNN_NOT_PROPAGATE_NAN));

  float alpha1 = 1.0f;  // 用于计算平均值
  float alpha2 = 1.0f;
  const float beta = 0.0f;
  CUDNN_CALL(cudnnOpTensor(cudnnHandle,
                           elementwiseDesc,  // 操作类型
                           &alpha1,          // 缩放因子 alpha
                           inputDesc, d_input_l,  // 第一个输入张量和描述符
                           &alpha2,               // 缩放因子 alpha
                           inputDesc, d_input_r,  // 第二个输入张量和描述符
                           &beta,                 // 缩放因子 bera
                           outputDesc, d_output));  // 输出张量和描述符

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDA_CALL(cudaFree(d_input_l));
  CUDA_CALL(cudaFree(d_input_r));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwiseDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
}

}  // namespace cuda_base

#include "cuda_base.hpp"

namespace cuda_base {

template void activation_test(float* input, float* output, size_t N, size_t C,
                              size_t H, size_t W, xhcl::op_t mode,
                              bool is_int);
template void activation_test(half* input, half* output, size_t N, size_t C,
                              size_t H, size_t W, xhcl::op_t mode,
                              bool is_int);

template <typename T>
void activation_test(T* input, T* output, size_t N, size_t C, size_t H,
                     size_t W, xhcl::op_t mode, bool is_int) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, N, C, H, W));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, N, C, H, W));

  const size_t total_size = N * C * H * W;

  T *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  CUDA_CALL(cudaMemcpy(d_input, input, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));

  // 激活函数描述符
  cudnnActivationDescriptor_t activationDesc;
  cudnnActivationMode_t cudnn_activation_mode;
  switch (mode) {
    case xhcl::op_t::relu:
      cudnn_activation_mode = CUDNN_ACTIVATION_RELU;
      break;
    case xhcl::op_t::sigmoid:
      cudnn_activation_mode = CUDNN_ACTIVATION_SIGMOID;
      break;
    case xhcl::op_t::tanh:
      cudnn_activation_mode = CUDNN_ACTIVATION_TANH;
      break;
    case xhcl::op_t::silu:
      cudnn_activation_mode = CUDNN_ACTIVATION_SIGMOID;
      break;
    default:
      printf("not support cudnnActivation mode!\n");
      return;
  }

  CUDNN_CALL(cudnnCreateActivationDescriptor(&activationDesc));
  CUDNN_CALL(
      cudnnSetActivationDescriptor(activationDesc,
                                   cudnn_activation_mode,  // 激活函数类型
                                   CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
                                   0.0));

  const float alpha = 1.0f;  // 用于计算平均值
  const float beta = 0.0f;

  CUDNN_CALL(cudnnActivationForward(cudnnHandle, activationDesc,
                                    &alpha,              // alpha 乘数
                                    inputDesc, d_input,  // 输入数据和描述符
                                    &beta,               // beta 乘数
                                    outputDesc,
                                    d_output));  // 输出数据和描述符

  if (mode == xhcl::op_t::silu) {
    cudnnOpTensorDescriptor_t elementwise_desc;
    cudnnCreateOpTensorDescriptor(&elementwise_desc);
    cudnnSetOpTensorDescriptor(elementwise_desc, CUDNN_OP_TENSOR_MUL,
                               CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);

    float alpha0_i = 1.0f;
    float alpha1_i = 1.0f;
    float beta_i = 0.0f;

    cudnnOpTensor(cudnnHandle, elementwise_desc, &alpha0_i, outputDesc,
                  d_output, &alpha1_i, inputDesc, d_input, &beta_i, outputDesc,
                  d_output);

    cudnnDestroyOpTensorDescriptor(elementwise_desc);
  }

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDNN_CALL(cudnnDestroyActivationDescriptor(activationDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
}

}  // namespace cuda_base

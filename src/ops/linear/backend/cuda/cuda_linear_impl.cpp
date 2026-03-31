#ifndef __CUDA_LINEAR_IMPL_CPP__
#define __CUDA_LINEAR_IMPL_CPP__

#include "cuda_linear_impl.hpp"

namespace xhcl {
namespace ops {

void linear_cuda::impl(xhcl::handle &handle, xhcl::tensor &input,
                       xhcl::tensor &output, xhcl::tensor &weight,
                       xhcl::tensor &bias, bool aten_linear_option) {
  // 创建 cuDNN 和 cuBLAS 句柄
  const size_t inputSize = input.t_desc->size;
  const size_t outputSize = output.t_desc->size;
  auto dtype = input.t_desc->type;
  cudnnHandle_t *cudnnHandle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
  cublasHandle_t *cublasHandle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;
  if (dtype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
    cuda_data_type = CUDA_R_16F;
  }
  cudnnTensorDescriptor_t *inputDesc = cudnn_desc_create(input);
  cudnnTensorDescriptor_t *outputDesc = cudnn_desc_create(output);
  cudnnTensorDescriptor_t *biasDesc = cudnn_desc_create(bias);

  // 分配 GPU 内存
  //   T *d_input = NULL, *d_output = NULL, *d_weight = NULL, *d_bias = NULL;
  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_weight = (static_cast<tensor_data *>(weight.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_bias = (static_cast<tensor_data *>(bias.ts_data)
                      ->getTensorPtr(handle, CUDA_BACKEND));

  // 矩阵乘法参数
  const float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(*cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, outputSize, 1,
                 inputSize, &alpha, d_weight, cuda_data_type, outputSize,
                 d_input, cuda_data_type, inputSize, &beta, d_output,
                 cuda_data_type, outputSize));

  // (cublasSgemv(cublasHandle, CUBLAS_OP_N, outputSize, inputSize, &alpha,
  //              d_weight, outputSize, d_input, 1, &beta, d_output, 1));

  // // 将偏置向量 b 添加到结果 y 中
  (cudnnAddTensor(*cudnnHandle, &alpha, *biasDesc, d_bias, &alpha, *outputDesc,
                  d_output));

  // 将结果复制回主机内存

  (cudnnDestroyTensorDescriptor(*inputDesc));
  (cudnnDestroyTensorDescriptor(*outputDesc));
  (cudnnDestroyTensorDescriptor(*biasDesc));
  delete inputDesc;
  delete outputDesc;
  delete biasDesc;
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_NORMALIZATION_IMPL_CPP__

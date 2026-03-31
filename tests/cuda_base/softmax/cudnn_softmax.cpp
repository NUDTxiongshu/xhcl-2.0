#include "cuda_base.hpp"

namespace cuda_base {

template void softmax_test(xhcl::op_t runway, xhcl::SoftmaxMode_t mode,
                           xhcl::format_tag format, xhcl::type datatype,
                           float* input, float* output, size_t N, size_t C,
                           size_t H, size_t W);
template void softmax_test(xhcl::op_t runway, xhcl::SoftmaxMode_t mode,
                           xhcl::format_tag format, xhcl::type datatype,
                           half* input, half* output, size_t N, size_t C,
                           size_t H, size_t W);
// template void softmax_test(xhcl::op_t runway, xhcl::SoftmaxMode_t mode,
//                   xhcl::format_tag format, xhcl::type datatype,
//                   int* input, int* output, size_t N, size_t C, size_t H,
//                   size_t W);
template <typename T>
void softmax_test(xhcl::op_t runway, xhcl::SoftmaxMode_t mode,
                  xhcl::format_tag format, xhcl::type datatype, T* input,
                  T* output, size_t N, size_t C, size_t H, size_t W) {
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  switch (format) {
    case xhcl::format_tag::NHWC:
      cudnn_format = CUDNN_TENSOR_NHWC;
      break;
    case xhcl::format_tag::NCHW:
      cudnn_format = CUDNN_TENSOR_NCHW;
      break;
    default:
      printf("not support cudnnTensorFormat_t!\n");
      return;
  }
  cudnnDataType_t cudnn_datatype;
  switch (datatype) {
    case xhcl::type::FP16:
      cudnn_datatype = CUDNN_DATA_HALF;
      break;
    case xhcl::type::FP32:
      cudnn_datatype = CUDNN_DATA_FLOAT;
      break;
    case xhcl::type::INT32:
      cudnn_datatype = CUDNN_DATA_INT32;
      break;
    default:
      printf("not support cudnnDataType_t!\n");
      return;
  }

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        N, C, H, W));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, N, C, H, W));

  const size_t total_size = N * C * H * W;

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(T)));

  CUDA_CALL(cudaMemcpy(d_input, input, total_size * sizeof(T),
                       cudaMemcpyHostToDevice));

  // Softmax计算选项描述符
  cudnnSoftmaxAlgorithm_t algorithm;
  switch (runway) {
    case xhcl::op_t::softmax_fast:
      algorithm = CUDNN_SOFTMAX_FAST;
      break;
    case xhcl::op_t::softmax_accurate:
      algorithm = CUDNN_SOFTMAX_ACCURATE;
      break;
    case xhcl::op_t::softmax_log:
      algorithm = CUDNN_SOFTMAX_LOG;
      break;
    default:
      printf("not support cudnnSoftmaxAlgorithm_t!\n");
      return;
  }

  cudnnSoftmaxMode_t cudnn_mode;
  switch (mode) {
    case xhcl::SoftmaxMode_t::channel:
      cudnn_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
      break;
    case xhcl::SoftmaxMode_t::instance:
      cudnn_mode = CUDNN_SOFTMAX_MODE_INSTANCE;
      break;
    default:
      printf("not support cudnnSoftmaxMode_t!\n");
      return;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;

  CUDNN_CALL(cudnnSoftmaxForward(cudnnHandle, algorithm, cudnn_mode, &alpha,
                                 inputDesc, d_input, &beta, outputDesc,
                                 d_output));

  // 将结果复制回主机内存
  CUDA_CALL(cudaMemcpy(output, d_output, total_size * sizeof(T),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
}
}  // namespace cuda_base

#include "cuda_base.hpp"

namespace cuda_base {

// void batchnormal_test_half(half* input, half* output, float* gamma, float*
// bt,
//                            float* mean, float* variance,
//                            xhcl::format_tag format, xhcl::dims adims) {
//   const size_t N = adims[0];
//   const size_t C = adims[1];
//   const size_t H = adims[2];
//   const size_t W = adims[3];
//   cudnnHandle_t cudnn;
//   CUDNN_CALL(cudnnCreate(&cudnn));
//   size_t inputSize = N * C * H * W;
//   float alpha = 1.0f;
//   float beta = 0.0f;
//   double epsilon = 1e-5;
//   double exponentialAverageFactor = 1.0;
//   // 分配 GPU 内存
//   half *d_input, *d_output;
//   float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
//       *d_savedInvVariance;
//   CUDA_CALL(cudaMalloc(&d_input, inputSize * sizeof(half)));
//   CUDA_CALL(cudaMalloc(&d_output, inputSize * sizeof(half)));
//   CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
//   CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
//   CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
//   CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
//   CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
//   CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));

//   // 拷贝数据到 GPU
//   CUDA_CALL(cudaMemcpy(d_input, input, inputSize * sizeof(half),
//                        cudaMemcpyHostToDevice));
//   CUDA_CALL(
//       cudaMemcpy(d_scale, gamma, C * sizeof(float), cudaMemcpyHostToDevice));
//   CUDA_CALL(cudaMemcpy(d_bias, bt, C * sizeof(float),
//   cudaMemcpyHostToDevice)); CUDA_CALL(cudaMemcpy(d_runningMean, mean, C *
//   sizeof(float),
//                        cudaMemcpyHostToDevice));
//   CUDA_CALL(cudaMemcpy(d_runningVariance, variance, C * sizeof(float),
//                        cudaMemcpyHostToDevice));

//   // 创建输入/输出张量描述符
//   cudnnTensorDescriptor_t inputDesc, outputDesc;
//   CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
//   CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
//   cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
//   if (format == xhcl::format_tag::NCHW) {
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
//                                           CUDNN_DATA_HALF, N, C, H, W));
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
//                                           CUDNN_DATA_HALF, N, C, H, W));

//     // 创建缩放/偏移张量描述符
//     CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
//                                           CUDNN_TENSOR_NCHW,
//                                           CUDNN_DATA_FLOAT, 1, C, 1, 1));
//   } else {
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NHWC,
//                                           CUDNN_DATA_HALF, N, C, H, W));
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NHWC,
//                                           CUDNN_DATA_HALF, N, C, H, W));

//     // 创建缩放/偏移张量描述符
//     CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
//     CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
//                                           CUDNN_TENSOR_NHWC,
//                                           CUDNN_DATA_FLOAT, 1, C, 1, 1));
//   }

//   CUDNN_CALL(cudnnBatchNormalizationForwardTraining(
//       cudnn, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, inputDesc, d_input,
//       outputDesc, d_output, bnScaleBiasMeanVarDesc, d_scale, d_bias,
//       exponentialAverageFactor, d_runningMean, d_runningVariance, epsilon,
//       d_savedMean, d_savedInvVariance));

//   CUDA_CALL(cudaMemcpy(output, d_output, inputSize * sizeof(half),
//                        cudaMemcpyDeviceToHost));
//   CUDA_CALL(cudaMemcpy(mean, d_runningMean, C * sizeof(float),
//                        cudaMemcpyDeviceToHost));
//   CUDA_CALL(cudaMemcpy(variance, d_runningVariance, C * sizeof(float),
//                        cudaMemcpyDeviceToHost));

//   // 清理资源
//   cudnnDestroyTensorDescriptor(inputDesc);
//   cudnnDestroyTensorDescriptor(outputDesc);
//   cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc);
//   CUDA_CALL(cudaFree(d_input));
//   CUDA_CALL(cudaFree(d_output));
//   CUDA_CALL(cudaFree(d_scale));
//   CUDA_CALL(cudaFree(d_bias));
//   CUDA_CALL(cudaFree(d_runningMean));
//   CUDA_CALL(cudaFree(d_runningVariance));
//   CUDA_CALL(cudaFree(d_savedMean));
//   CUDA_CALL(cudaFree(d_savedInvVariance));
//   cudnnDestroy(cudnn);
// }

template void batchnormal_test(float* input, float* output, float* gamma,
                               float* bt, float* mean, float* variance,
                               xhcl::format_tag format, xhcl::dims adims,
                               bool is_int);
template void batchnormal_test(half* input, half* output, float* gamma,
                               float* bt, float* mean, float* variance,
                               xhcl::format_tag format, xhcl::dims adims,
                               bool is_int);

template <typename T>
void batchnormal_test(T* input, T* output, float* gamma, float* bt, float* mean,
                      float* variance, xhcl::format_tag format,
                      xhcl::dims adims, bool is_int) {
  const size_t N = adims[0];
  const size_t C = adims[1];
  const size_t H = adims[2];
  const size_t W = adims[3];
  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
  }
  cudnnHandle_t cudnn;
  CUDNN_CALL(cudnnCreate(&cudnn));
  size_t inputSize = N * C * H * W;
  float alpha = 1.0f;
  float beta = 0.0f;
  float epsilon = 1e-5;
  double exponentialAverageFactor = 1.0;
  // 分配 GPU 内存
  T *d_input, *d_output;
  float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
      *d_savedInvVariance;
  CUDA_CALL(cudaMalloc(&d_input, inputSize * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_output, inputSize * sizeof(T)));
  CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));

  // 拷贝数据到 GPU
  CUDA_CALL(cudaMemcpy(d_input, input, inputSize * sizeof(T),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(
      cudaMemcpy(d_scale, gamma, C * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_bias, bt, C * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_runningMean, mean, C * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_runningVariance, variance, C * sizeof(float),
                       cudaMemcpyHostToDevice));

  // 创建输入/输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
  if (format == xhcl::format_tag::NCHW) {
    CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                          cudnn_data_type, N, C, H, W));
    CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                          cudnn_data_type, N, C, H, W));

    // 创建缩放/偏移张量描述符
    CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
    CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                          CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                          1, C, 1, 1));
  } else {
    CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NHWC,
                                          cudnn_data_type, N, C, H, W));
    CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NHWC,
                                          cudnn_data_type, N, C, H, W));

    // 创建缩放/偏移张量描述符
    CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
    CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc,
                                          CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT,
                                          1, C, 1, 1));
  }

  CUDNN_CALL(cudnnBatchNormalizationForwardTraining(
      cudnn, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, inputDesc, d_input,
      outputDesc, d_output, bnScaleBiasMeanVarDesc, d_scale, d_bias,
      exponentialAverageFactor, d_runningMean, d_runningVariance, epsilon,
      d_savedMean, d_savedInvVariance));

  CUDA_CALL(cudaMemcpy(output, d_output, inputSize * sizeof(T),
                       cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(mean, d_runningMean, C * sizeof(float),
                       cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(variance, d_runningVariance, C * sizeof(float),
                       cudaMemcpyDeviceToHost));

  // 清理资源
  cudnnDestroyTensorDescriptor(inputDesc);
  cudnnDestroyTensorDescriptor(outputDesc);
  cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc);
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_scale));
  CUDA_CALL(cudaFree(d_bias));
  CUDA_CALL(cudaFree(d_runningMean));
  CUDA_CALL(cudaFree(d_runningVariance));
  CUDA_CALL(cudaFree(d_savedMean));
  CUDA_CALL(cudaFree(d_savedInvVariance));
  cudnnDestroy(cudnn);
}

}  // namespace cuda_base

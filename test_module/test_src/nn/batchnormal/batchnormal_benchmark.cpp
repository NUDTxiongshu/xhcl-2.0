#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast batchnormal fp32") {
  std::vector<int64_t> test_shape = {1, 256, 96, 96};
  int64_t size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    size *= test_shape[j];
  }
  int64_t N = test_shape[0];
  int64_t C = test_shape[1];
  int64_t H = test_shape[2];
  int64_t W = test_shape[3];

  std::string test_info;

  test_info = "[Fast|CHANNEL|NCHW]";
  std::string per_dims_size = "[" + std::to_string(N) + ", " +
                              std::to_string(C) + ", " + std::to_string(H) +
                              ", " + std::to_string(W) + "]";

  std::vector<float> input(size, 1.0f);
  test_base::random_vector(input, 2);

  std::vector<float> gamma(C, 1.0f);
  std::vector<float> bt(C, 0.0f);
  std::vector<float> mean(C, 0.0f);
  std::vector<float> variance(C, 0.0f);

  std::vector<float> output(size, 0.0f);
  std::vector<float> compare_output(size, 0.0f);

  float alpha = 1.0f;
  float beta = 0.0f;
  float epsilon = 1e-5;
  double exponentialAverageFactor = 1.0;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  cudnn_format = CUDNN_TENSOR_NCHW;

  cudnnDataType_t cudnn_datatype;
  cudnn_datatype = CUDNN_DATA_FLOAT;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        N, C, H, W));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, N, C, H, W));
  // 创建缩放/偏移张量描述符
  cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&bnScaleBiasMeanVarDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(bnScaleBiasMeanVarDesc, cudnn_format,
                                        cudnn_datatype, 1, C, 1, 1));

  const size_t total_size = N * C * H * W;

  void *d_input, *d_output;
  float *d_scale, *d_bias, *d_runningMean, *d_runningVariance, *d_savedMean,
      *d_savedInvVariance;
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_scale, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_bias, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_runningMean, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_runningVariance, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_savedMean, C * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_savedInvVariance, C * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), total_size * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_scale, gamma.data(), C * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(
      cudaMemcpy(d_bias, bt.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_runningMean, mean.data(), C * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_runningVariance, variance.data(), C * sizeof(float),
                       cudaMemcpyHostToDevice));

  CUDNN_CALL(cudnnBatchNormalizationForwardTraining(
      cudnnHandle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, inputDesc, d_input,
      outputDesc, d_output, bnScaleBiasMeanVarDesc, d_scale, d_bias,
      exponentialAverageFactor, d_runningMean, d_runningVariance, epsilon,
      d_savedMean, d_savedInvVariance));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       total_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;

  xhcl::format_tag format = xhcl::format_tag::NCHW;

  auto i_tensor =
      xhcl::tensor(handle, input.data(), {N, C, H, W}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {N, C, H, W}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto g_tensor =
      xhcl::tensor(handle, gamma.data(), {1, C, 1, 1}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto b_tensor =
      xhcl::tensor(handle, bt.data(), {1, C, 1, 1}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto m_tensor =
      xhcl::tensor(handle, mean.data(), {1, C, 1, 1}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto v_tensor =
      xhcl::tensor(handle, variance.data(), {1, C, 1, 1},
                      xhcl::type::FP32, xhcl::format_tag::NCHW);

  xhcl::ops::normalization normal(handle, xhcl::op_t::batch_norm,
                                     i_tensor, o_tensor, g_tensor, b_tensor,
                                     m_tensor, v_tensor);

  normal.run();
  handle.sync();
  xhcl::memcpy_d2h(o_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-3));

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

#ifdef BENCHMARK
  ankerl::nanobench::Bench b;
  b.title(test_info + per_dims_size)
      .unit("float")
      .warmup(warmup)
      .epochs(epochs)
      .relative(true)
      .epochIterations(200);
  b.performanceCounters(true);

#ifdef CUDNN
  b.run("batchnormal_cudnn_fp32", [&]() {
    CUDNN_CALL(cudnnBatchNormalizationForwardTraining(
        cudnnHandle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, inputDesc, d_input,
        outputDesc, d_output, bnScaleBiasMeanVarDesc, d_scale, d_bias,
        exponentialAverageFactor, d_runningMean, d_runningVariance, epsilon,
        d_savedMean, d_savedInvVariance));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(bnScaleBiasMeanVarDesc));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_scale));
  CUDA_CALL(cudaFree(d_bias));
  CUDA_CALL(cudaFree(d_runningMean));
  CUDA_CALL(cudaFree(d_runningVariance));
  CUDA_CALL(cudaFree(d_savedMean));
  CUDA_CALL(cudaFree(d_savedInvVariance));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

  b.run("batchnormal_sycl_fp32", [&]() {
    normal.run();
    handle.sync();
  });
#endif
}

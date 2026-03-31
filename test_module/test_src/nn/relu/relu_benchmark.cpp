#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast relu fp32") {
  std::vector<int64_t> test_shape = {1, 256, 128, 128};
  int64_t size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    size *= test_shape[j];
  }
  int64_t N = test_shape[0];
  int64_t C = test_shape[1];
  int64_t H = test_shape[2];
  int64_t W = test_shape[3];

  std::string test_info;

  test_info = "RELU TEST";
  std::string per_dims_size = "[" + std::to_string(N) + ", " +
                              std::to_string(C) + ", " + std::to_string(H) +
                              ", " + std::to_string(W) + "]";

  std::vector<float> input(size, 1.0f);
  test_base::random_vector(input);

  std::vector<float> output(size, 0.0f);
  std::vector<float> compare_output(size, 0.0f);

  float alpha = 1.0f;
  float beta = 0.0f;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, 1, 1, 1, size));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, 1, 1, 1, size));

  const size_t total_size = N * C * H * W;

  float *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(float)));

  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), total_size * sizeof(float),
                       cudaMemcpyHostToDevice));

  // 激活函数描述符
  cudnnActivationMode_t cudnn_activation_mode;
  cudnn_activation_mode = CUDNN_ACTIVATION_RELU;

  cudnnActivationDescriptor_t activationDesc;
  CUDNN_CALL(cudnnCreateActivationDescriptor(&activationDesc));
  CUDNN_CALL(
      cudnnSetActivationDescriptor(activationDesc,
                                   cudnn_activation_mode,  // 激活函数类型
                                   CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
                                   0.0));

  CUDNN_CALL(cudnnActivationForward(cudnnHandle, activationDesc,
                                    &alpha,              // alpha 乘数
                                    inputDesc, d_input,  // 输入数据和描述符
                                    &beta,               // beta 乘数
                                    outputDesc,
                                    d_output));  // 输出数据和描述符
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       total_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;

  xhcl::op_t runway = xhcl::op_t::relu;
  xhcl::format_tag format = xhcl::format_tag::NCHW;

  xhcl::tensor input_tensor =
      xhcl::tensor(handle, {1, 1, 1, size}, xhcl::type::FP32, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {1, 1, 1, size}, xhcl::type::FP32, format);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::ops::activation relu(handle, runway, input_tensor, output_tensor);

  relu.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-6));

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
  b.run("relu_cudnn_fp32", [&]() {
    cudnnActivationForward(cudnnHandle, activationDesc,
                           &alpha,              // alpha 乘数
                           inputDesc, d_input,  // 输入数据和描述符
                           &beta,               // beta 乘数
                           outputDesc,
                           d_output);  // 输出数据和描述符
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyActivationDescriptor(activationDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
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

  b.run("relu_sycl_fp32", [&]() {
    relu.run();
    handle.sync();
  });
#endif
}

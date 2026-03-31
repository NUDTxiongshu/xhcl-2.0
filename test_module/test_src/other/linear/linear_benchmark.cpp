#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"
#include <cublas_v2.h>

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast linear fp32") {
  int64_t size = 64 * 7;

  std::string test_info;

  test_info = "LINEAR TEST";
  std::string per_dims_size = "[" + std::to_string(size) + "]";

  std::vector<float> input(size, 1.0f);
  std::vector<float> weight(2 * size * size, 1.0f);
  std::vector<float> bias(2 * size, 0.0f);
  test_base::random_vector(input);
  test_base::random_vector(weight);
  test_base::random_vector(bias);

  std::vector<float> output(2 * size, 0.0f);
  std::vector<float> compare_output(2 * size, 0.0f);

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  cublasHandle_t cublasHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  cublasCreate(&cublasHandle);

  int64_t o_size = size * 2;

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;

  // 创建张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc, biasDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&biasDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, size, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, o_size, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(biasDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, o_size, 1, 1));

  void *d_input, *d_output, *d_weight, *d_bias;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(float) * size));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(float) * o_size));
  CUDA_CALL(cudaMalloc(&d_weight, sizeof(float) * size * o_size));
  CUDA_CALL(cudaMalloc(&d_bias, sizeof(float) * o_size));

  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(float) * size,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_weight, weight.data(), sizeof(float) * size * o_size,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_bias, bias.data(), sizeof(float) * o_size,
                       cudaMemcpyHostToDevice));

  float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, o_size, 1,
                 size, &alpha, d_weight, cuda_data_type, o_size,
                 d_input, cuda_data_type, size, &beta, d_output,
                 cuda_data_type, o_size));
  // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                            outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, sizeof(float) * o_size,
                           cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input_tensor =
      xhcl::tensor(handle, input.data(), {1, size, 1, 1},
      xhcl::type::FP32, format);
  xhcl::tensor weight_tensor =
      xhcl::tensor(handle, weight.data(), {1, size * 2, size, 1},
      xhcl::type::FP32, format);
  xhcl::tensor bias_tensor =
      xhcl::tensor(handle, bias.data(), {1, size * 2, 1, 1},
      xhcl::type::FP32, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output.data(), {1, size * 2, 1, 1},
      xhcl::type::FP32, format);

  xhcl::ops::linear linear(handle, xhcl::op_t::forward, input_tensor,
                                  output_tensor, weight_tensor, bias_tensor);

  linear.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-4));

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
  b.run("linear_cudnn_fp32", [&]() {
    (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, o_size, 1,
                 size, &alpha, d_weight, cuda_data_type, o_size,
                 d_input, cuda_data_type, size, &beta, d_output,
                 cuda_data_type, o_size));
    // 将偏置向量 b 添加到结果 y 中
    CUDNN_CALL(cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                              outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_weight));
  CUDA_CALL(cudaFree(d_bias));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(biasDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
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

  b.run("linear_sycl_fp32", [&]() {
    linear.run();
    handle.sync();
  });
#endif
}

TEST_CASE("testing fast linear fp16") {
  int64_t size = 64 * 7;

  std::string test_info;

  test_info = "LINEAR TEST";
  std::string per_dims_size = "[" + std::to_string(size) + "]";

  std::vector<half> input(size, 1.0f);
  std::vector<half> weight(2 * size * size, 1.0f);
  std::vector<half> bias(2 * size, 0.0f);
  test_base::random_vector(input);
  test_base::random_vector(weight);
  test_base::random_vector(bias);

  std::vector<half> output(2 * size, 0.0f);
  std::vector<half> compare_output(2 * size, 0.0f);

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  cublasHandle_t cublasHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  cublasCreate(&cublasHandle);

  int64_t o_size = size * 2;

  auto cudnn_data_type = CUDNN_DATA_HALF;
  auto cuda_data_type = CUDA_R_16F;

  // 创建张量描述符
  cudnnTensorDescriptor_t inputDesc, outputDesc, biasDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&biasDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, size, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, o_size, 1, 1));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(biasDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_data_type, 1, o_size, 1, 1));

  void *d_input, *d_output, *d_weight, *d_bias;
  CUDA_CALL(cudaMalloc(&d_input, sizeof(half) * size));
  CUDA_CALL(cudaMalloc(&d_output, sizeof(half) * o_size));
  CUDA_CALL(cudaMalloc(&d_weight, sizeof(half) * size * o_size));
  CUDA_CALL(cudaMalloc(&d_bias, sizeof(half) * o_size));

  CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(half) * size,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_weight, weight.data(), sizeof(half) * size * o_size,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(d_bias, bias.data(), sizeof(half) * o_size,
                       cudaMemcpyHostToDevice));

  float alpha = 1.0f, beta = 0.0f;

  // 执行矩阵乘法 y = alpha * W * x + beta * y
  (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, o_size, 1,
                 size, &alpha, d_weight, cuda_data_type, o_size,
                 d_input, cuda_data_type, size, &beta, d_output,
                 cuda_data_type, o_size));
  // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                            outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, sizeof(half) * o_size,
                           cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input_tensor =
      xhcl::tensor(handle, input.data(), {1, size, 1, 1},
      xhcl::type::FP16, format);
  xhcl::tensor weight_tensor =
      xhcl::tensor(handle, weight.data(), {1, size * 2, size, 1},
      xhcl::type::FP16, format);
  xhcl::tensor bias_tensor =
      xhcl::tensor(handle, bias.data(), {1, size * 2, 1, 1},
      xhcl::type::FP16, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output.data(), {1, size * 2, 1, 1},
      xhcl::type::FP16, format);

  xhcl::ops::linear linear(handle, xhcl::op_t::forward, input_tensor,
                                  output_tensor, weight_tensor, bias_tensor);

  linear.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<half>(compare_output, output, 1E-2));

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
      .unit("half")
      .warmup(warmup)
      .epochs(epochs)
      .relative(true)
      .epochIterations(200);
  b.performanceCounters(true);

#ifdef CUDNN
  b.run("linear_cudnn_fp16", [&]() {
    (cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, o_size, 1,
                 size, &alpha, d_weight, cuda_data_type, o_size,
                 d_input, cuda_data_type, size, &beta, d_output,
                 cuda_data_type, o_size));
    // 将偏置向量 b 添加到结果 y 中
    CUDNN_CALL(cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                              outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(d_weight));
  CUDA_CALL(cudaFree(d_bias));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(biasDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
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

  b.run("linear_sycl_fp16", [&]() {
    linear.run();
    handle.sync();
  });
#endif
}

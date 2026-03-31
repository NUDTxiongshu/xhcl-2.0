#include <cublas_v2.h>

#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast addmm fp32") {
  int64_t M = 512, K = 512, N = 512;
  int64_t size = M * N;
  std::string test_info;

  test_info = "ADDMM TEST";
  std::string per_dims_size =
      "[" + std::to_string(M) + ", " + std::to_string(N) + "]";

  std::vector<float> input0(size, 1.0f);
  std::vector<float> input1(M * K, 1.0f);
  std::vector<float> input2(K * N, 1.0f);
  test_base::random_vector(input0, 2);
  test_base::random_vector(input1, 2);
  test_base::random_vector(input2, 2);

  std::vector<float> output(size, 0.0f);
  std::vector<float> compare_output(size, 0.0f);

  float alpha = 1.0f;
  float beta = 1.0f;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  cublasHandle_t cublasHandle;
  cublasCreate(&cublasHandle);

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format = CUDNN_TENSOR_NCHW;
  cudnnDataType_t cudnn_datatype = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        1, 1, 1, size));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, 1, 1, 1, size));

  void *d_input0, *d_input1, *d_input2, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, size * sizeof(float)));

  CUDA_CALL(cudaMalloc(&d_input0, size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input1, M * K * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input1, input1.data(), M * K * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input2, K * N * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input2, input2.data(), K * N * sizeof(float),
                       cudaMemcpyHostToDevice));
  // 执行矩阵乘法 y = alpha * W * x + beta * y
  cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                d_input2, cuda_data_type, N, d_input1, cuda_data_type, K, &beta,
                d_output, cuda_data_type, N);
  // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0, &alpha,
                            outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, size * sizeof(float),
                       cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input0_tensor = xhcl::tensor(
      handle, input0.data(), {1, 1, M, N}, xhcl::type::FP32, format);
  xhcl::tensor input1_tensor = xhcl::tensor(
      handle, input1.data(), {1, 1, M, K}, xhcl::type::FP32, format);
  xhcl::tensor input2_tensor = xhcl::tensor(
      handle, input2.data(), {1, 1, K, N}, xhcl::type::FP32, format);
  xhcl::tensor output_tensor = xhcl::tensor(
      handle, output.data(), {1, 1, M, N}, xhcl::type::FP32, format);

  xhcl::ops::fusion addmm(handle, xhcl::op_t::addmm, input0_tensor,
                             input1_tensor, input2_tensor, output_tensor);

  addmm.run();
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
  b.run("addmm_cudnn_fp32", [&]() {
    // 执行矩阵乘法 y = alpha * W * x + beta * y
    cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                  d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                  &beta, d_output, cuda_data_type, N);
    // 将偏置向量 b 添加到结果 y 中
    CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0, &alpha,
                              outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
  CUDA_CALL(cudaFree(d_input0));
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input2));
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

  b.run("addmm_sycl_fp32", [&]() {
    addmm.run();
    handle.sync();
  });
#endif
}

TEST_CASE("testing fast addmm fp32") {
  int64_t M = 512, K = 512, N = 512;
  int64_t size = M * N;
  std::string test_info;

  test_info = "ADDMM TEST";
  std::string per_dims_size =
      "[" + std::to_string(M) + ", " + std::to_string(N) + "]";

  std::vector<half> input0(size, 1.0f);
  std::vector<half> input1(M * K, 1.0f);
  std::vector<half> input2(K * N, 1.0f);
  test_base::random_vector(input0, 2);
  test_base::random_vector(input1, 2);
  test_base::random_vector(input2, 2);

  std::vector<half> output(size, 0.0f);
  std::vector<half> compare_output(size, 0.0f);

  float alpha = 1.0f;
  float beta = 1.0f;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  cublasHandle_t cublasHandle;
  cublasCreate(&cublasHandle);

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format = CUDNN_TENSOR_NCHW;
  cudnnDataType_t cudnn_datatype = CUDNN_DATA_HALF;
  auto cuda_data_type = CUDA_R_16F;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        1, 1, 1, size));

  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, 1, 1, 1, size));

  void *d_input0, *d_input1, *d_input2, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, size * sizeof(half)));

  CUDA_CALL(cudaMalloc(&d_input0, size * sizeof(half)));
  CUDA_CALL(cudaMemcpy(d_input0, input0.data(), size * sizeof(half),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input1, M * K * sizeof(half)));
  CUDA_CALL(cudaMemcpy(d_input1, input1.data(), M * K * sizeof(half),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_input2, K * N * sizeof(half)));
  CUDA_CALL(cudaMemcpy(d_input2, input2.data(), K * N * sizeof(half),
                       cudaMemcpyHostToDevice));
  // 执行矩阵乘法 y = alpha * W * x + beta * y
  cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                d_input2, cuda_data_type, N, d_input1, cuda_data_type, K, &beta,
                d_output, cuda_data_type, N);
  // 将偏置向量 b 添加到结果 y 中
  CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0, &alpha,
                            outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, size * sizeof(half),
                       cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input0_tensor = xhcl::tensor(
      handle, input0.data(), {1, 1, M, N}, xhcl::type::FP16, format);
  xhcl::tensor input1_tensor = xhcl::tensor(
      handle, input1.data(), {1, 1, M, K}, xhcl::type::FP16, format);
  xhcl::tensor input2_tensor = xhcl::tensor(
      handle, input2.data(), {1, 1, K, N}, xhcl::type::FP16, format);
  xhcl::tensor output_tensor = xhcl::tensor(
      handle, output.data(), {1, 1, M, N}, xhcl::type::FP16, format);

  xhcl::ops::fusion addmm(handle, xhcl::op_t::addmm, input0_tensor,
                             input1_tensor, input2_tensor, output_tensor);

  addmm.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<half>(compare_output, output, 1E-4));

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
  b.run("addmm_cudnn_fp16", [&]() {
    // 执行矩阵乘法 y = alpha * W * x + beta * y
    cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                  d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                  &beta, d_output, cuda_data_type, N);
    // 将偏置向量 b 添加到结果 y 中
    CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0, &alpha,
                              outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
  (cublasDestroy(cublasHandle));
  CUDA_CALL(cudaFree(d_input0));
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input2));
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

  b.run("addmm_sycl_fp16", [&]() {
    addmm.run();
    handle.sync();
  });
#endif
}

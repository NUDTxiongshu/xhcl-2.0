#include <cublas_v2.h>

#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast matmul fp32") {
  int64_t size = 4096;
  int64_t M = size, K = size, N = size;
  std::string test_info;

  test_info = "matmul TEST";
  std::string per_dims_size =
      "[" + std::to_string(M) + ", " + std::to_string(N) + "]";

  std::vector<float> input0(M * K, 1.0f);
  std::vector<float> input1(K * N, 1.0f);
  test_base::random_vector(input0);
  test_base::random_vector(input1);

  std::vector<float> output(M * N, 0.0f);
  std::vector<float> compare_output(M * N, 0.0f);

  float value = 1.0f;

#ifdef CUDNN
  cublasHandle_t cublasHandle;
  cublasCreate(&cublasHandle);

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;
  // Scaling factors
  float alpha = static_cast<float>(1.0);
  float beta = static_cast<float>(0.0);
  // Allocate device memory for A, B, and C
  size_t input1_size = M * K * sizeof(float);
  size_t input2_size = K * N * sizeof(float);
  size_t output_size = M * N * sizeof(float);

  float *d_input1, *d_input2, *d_output;
  cudaMalloc(&d_input1, input1_size);
  cudaMalloc(&d_input2, input2_size);
  cudaMalloc(&d_output, output_size);

  // Copy host memory to device memory
  cudaMemcpy(d_input1, input0.data(), input1_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_input2, input1.data(), input2_size, cudaMemcpyHostToDevice);

  // Call cuBLAS function for batched matmul
  // Call cuBLAS function for  matmul
  cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                d_input2, cuda_data_type, N, d_input1, cuda_data_type, K, &beta,
                d_output, cuda_data_type, N);
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, output_size,
                       cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input0_tensor = xhcl::tensor(
      handle, input0.data(), {1, 1, size, size}, xhcl::type::FP32, format);
  xhcl::tensor input1_tensor = xhcl::tensor(
      handle, input1.data(), {1, 1, size, size}, xhcl::type::FP32, format);
  xhcl::tensor output_tensor = xhcl::tensor(
      handle, output.data(), {1, 1, size, size}, xhcl::type::FP32, format);

  xhcl::ops::matmul matmul(handle, input0_tensor, input1_tensor, output_tensor);

  matmul.run();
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
  b.run("matmul_cudnn_fp32", [&]() {
    // Call cuBLAS function for  matmul
    cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                  d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                  &beta, d_output, cuda_data_type, N);
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input1));
  CUDA_CALL(cudaFree(d_input2));
  CUDA_CALL(cudaFree(d_output));
  cublasDestroy(cublasHandle);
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

  b.run("matmul_sycl_fp32", [&]() {
    matmul.run();
    handle.sync();
  });
#endif
}

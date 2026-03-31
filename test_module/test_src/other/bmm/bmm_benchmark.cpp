#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"
#include <cublas_v2.h>

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast bmm fp32") {
  int64_t size = 48, B = 32;
  int64_t M = size, K = size, N = size;
  std::string test_info;

  test_info = "BMM TEST";
  std::string per_dims_size = "[" + std::to_string(M) + ", " +
                              std::to_string(N) + "]";

  std::vector<float> input0(B * M * K, 1.0f);
  std::vector<float> input1(B * K * N, 1.0f);
  test_base::random_vector(input0);
  test_base::random_vector(input1);

  std::vector<float> output(B * M * N, 0.0f);
  std::vector<float> compare_output(B * M * N, 0.0f);

  float value = 1.0f;

#ifdef CUDNN
  cublasHandle_t cublasHandle;
  cublasCreate(&cublasHandle);

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  auto cuda_data_type = CUDA_R_32F;
  // Scaling factors
  float alpha = static_cast<float>(1.0);
  float beta = static_cast<float>(0.0);
  int batchCount = B;
  // Allocate device memory for A, B, and C
  float *d_A, *d_B, *d_C;
  size_t sizeA = batchCount * M * K * sizeof(float);
  size_t sizeB = batchCount * K * N * sizeof(float);
  size_t sizeC = batchCount * M * N * sizeof(float);

  cudaMalloc(&d_A, sizeA);
  cudaMalloc(&d_B, sizeB);
  cudaMalloc(&d_C, sizeC);

  // Copy host memory to device memory
  cudaMemcpy(d_A, input0.data(), sizeA, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, input1.data(), sizeB, cudaMemcpyHostToDevice);

  // Array of pointers for batched multiplication
  float** A_array = new float*[batchCount];
  float** B_array = new float*[batchCount];
  float** C_array = new float*[batchCount];

  for (int i = 0; i < batchCount; i++) {
    A_array[i] = d_A + i * M * K;
    B_array[i] = d_B + i * K * N;
    C_array[i] = d_C + i * M * N;
  }

  // Allocate memory for the device-side pointer arrays
  float** d_A_array;
  float** d_B_array;
  float** d_C_array;
  cudaMalloc(&d_A_array, batchCount * sizeof(float*));
  cudaMalloc(&d_B_array, batchCount * sizeof(float*));
  cudaMalloc(&d_C_array, batchCount * sizeof(float*));

  // Copy pointer arrays to the device
  cudaMemcpy(d_A_array, A_array, batchCount * sizeof(float*),
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_B_array, B_array, batchCount * sizeof(float*),
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_C_array, C_array, batchCount * sizeof(float*),
              cudaMemcpyHostToDevice);
  // Call cuBLAS function for batched GEMM
  cublasGemmBatchedEx(
      cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
      N, M, K,      // Matrix dimensions
      &alpha,       // Alpha
      reinterpret_cast<void**>(d_B_array), cuda_data_type, N,  // A
      reinterpret_cast<void**>(d_A_array), cuda_data_type, K,  // B
      &beta,                                               // Beta
      reinterpret_cast<void**>(d_C_array), cuda_data_type, N,  // C
      batchCount,            // Number of matrices in the batch
      cuda_data_type,            // Compute data type
      CUBLAS_GEMM_DEFAULT);  // Default algorithm
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_C, sizeC,
                           cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input0_tensor =
      xhcl::tensor(handle, input0.data(), {B, 1, size, size},
      xhcl::type::FP32, format);
  xhcl::tensor input1_tensor =
      xhcl::tensor(handle, input1.data(), {B, 1, size, size},
      xhcl::type::FP32, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output.data(), {B, 1, size, size},
      xhcl::type::FP32, format);

  xhcl::ops::fusion bmm(handle, xhcl::op_t::bmm, input0_tensor,
                                  input1_tensor, output_tensor);

  bmm.run();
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
  b.run("bmm_cudnn_fp32", [&]() {
    // Call cuBLAS function for batched GEMM
    cublasGemmBatchedEx(
        cublasHandle, CUBLAS_OP_N,
        CUBLAS_OP_N,  // No transpose
        N, M, K,      // Matrix dimensions
        &alpha,       // Alpha
        reinterpret_cast<void**>(d_B_array), cuda_data_type, N,  // A
        reinterpret_cast<void**>(d_A_array), cuda_data_type, K,  // B
        &beta,                                               // Beta
        reinterpret_cast<void**>(d_C_array), cuda_data_type, N,  // C
        batchCount,            // Number of matrices in the batch
        cuda_data_type,            // Compute data type
        CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_A));
  CUDA_CALL(cudaFree(d_B));
  CUDA_CALL(cudaFree(d_C));
  CUDA_CALL(cudaFree(d_A_array));
  CUDA_CALL(cudaFree(d_B_array));
  CUDA_CALL(cudaFree(d_C_array));
  delete[] A_array;
  delete[] B_array;
  delete[] C_array;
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

  b.run("bmm_sycl_fp32", [&]() {
    bmm.run();
    handle.sync();
  });
#endif
}

TEST_CASE("testing fast bmm fp16") {
  int64_t size = 48, B = 32;
  int64_t M = size, K = size, N = size;
  std::string test_info;

  test_info = "BMM TEST";
  std::string per_dims_size = "[" + std::to_string(M) + ", " +
                              std::to_string(N) + "]";

  std::vector<half> input0(B * M * K, 1.0f);
  std::vector<half> input1(B * K * N, 1.0f);
  test_base::random_vector(input0);
  test_base::random_vector(input1);

  std::vector<half> output(B * M * N, 0.0f);
  std::vector<half> compare_output(B * M * N, 0.0f);

  float value = 1.0f;

#ifdef CUDNN
  cublasHandle_t cublasHandle;
  cublasCreate(&cublasHandle);

  auto cudnn_data_type = CUDNN_DATA_HALF;
  auto cuda_data_type = CUDA_R_16F;
  // Scaling factors
  float alpha = static_cast<float>(1.0);
  float beta = static_cast<float>(0.0);
  int batchCount = B;
  // Allocate device memory for A, B, and C
  half *d_A, *d_B, *d_C;
  size_t sizeA = batchCount * M * K * sizeof(half);
  size_t sizeB = batchCount * K * N * sizeof(half);
  size_t sizeC = batchCount * M * N * sizeof(half);

  cudaMalloc(&d_A, sizeA);
  cudaMalloc(&d_B, sizeB);
  cudaMalloc(&d_C, sizeC);

  // Copy host memory to device memory
  cudaMemcpy(d_A, input0.data(), sizeA, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, input1.data(), sizeB, cudaMemcpyHostToDevice);

  // Array of pointers for batched multiplication
  half** A_array = new half*[batchCount];
  half** B_array = new half*[batchCount];
  half** C_array = new half*[batchCount];

  for (int i = 0; i < batchCount; i++) {
    A_array[i] = d_A + i * M * K;
    B_array[i] = d_B + i * K * N;
    C_array[i] = d_C + i * M * N;
  }

  // Allocate memory for the device-side pointer arrays
  half** d_A_array;
  half** d_B_array;
  half** d_C_array;
  cudaMalloc(&d_A_array, batchCount * sizeof(half*));
  cudaMalloc(&d_B_array, batchCount * sizeof(half*));
  cudaMalloc(&d_C_array, batchCount * sizeof(half*));

  // Copy pointer arrays to the device
  cudaMemcpy(d_A_array, A_array, batchCount * sizeof(half*),
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_B_array, B_array, batchCount * sizeof(half*),
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_C_array, C_array, batchCount * sizeof(half*),
              cudaMemcpyHostToDevice);
  // Call cuBLAS function for batched GEMM
  cublasGemmBatchedEx(
      cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
      N, M, K,      // Matrix dimensions
      &alpha,       // Alpha
      reinterpret_cast<void**>(d_B_array), cuda_data_type, N,  // A
      reinterpret_cast<void**>(d_A_array), cuda_data_type, K,  // B
      &beta,                                               // Beta
      reinterpret_cast<void**>(d_C_array), cuda_data_type, N,  // C
      batchCount,            // Number of matrices in the batch
      cuda_data_type,            // Compute data type
      CUBLAS_GEMM_DEFAULT);  // Default algorithm
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_C, sizeC,
                           cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::DEFAULT;

  xhcl::tensor input0_tensor =
      xhcl::tensor(handle, input0.data(), {B, 1, size, size},
      xhcl::type::FP16, format);
  xhcl::tensor input1_tensor =
      xhcl::tensor(handle, input1.data(), {B, 1, size, size},
      xhcl::type::FP16, format);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, output.data(), {B, 1, size, size},
      xhcl::type::FP16, format);

  xhcl::ops::fusion bmm(handle, xhcl::op_t::bmm, input0_tensor,
                                  input1_tensor, output_tensor);

  bmm.run();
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
  b.run("bmm_cudnn_fp16", [&]() {
    // Call cuBLAS function for batched GEMM
    cublasGemmBatchedEx(
        cublasHandle, CUBLAS_OP_N,
        CUBLAS_OP_N,  // No transpose
        N, M, K,      // Matrix dimensions
        &alpha,       // Alpha
        reinterpret_cast<void**>(d_B_array), cuda_data_type, N,  // A
        reinterpret_cast<void**>(d_A_array), cuda_data_type, K,  // B
        &beta,                                               // Beta
        reinterpret_cast<void**>(d_C_array), cuda_data_type, N,  // C
        batchCount,            // Number of matrices in the batch
        cuda_data_type,            // Compute data type
        CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_A));
  CUDA_CALL(cudaFree(d_B));
  CUDA_CALL(cudaFree(d_C));
  CUDA_CALL(cudaFree(d_A_array));
  CUDA_CALL(cudaFree(d_B_array));
  CUDA_CALL(cudaFree(d_C_array));
  delete[] A_array;
  delete[] B_array;
  delete[] C_array;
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

  b.run("bmm_sycl_fp16", [&]() {
    bmm.run();
    handle.sync();
  });
#endif
}

#include "benchmark_common.hpp"

// #define CUDNN_BENCHMARK
#define BMM_BENCHMARK_FP32
#define BMM_BENCHMARK_FP16

extern int32_t warmup;
extern int32_t epochs;

// std::vector<int32_t> testSizes_bmm = {48,  64,  80,  96,  112, 128, 144, 160,
//                                       176, 192, 208, 224, 240, 256, 272};
/* for performance test */
std::vector<int32_t> testSizes_bmm = {192, 208, 224, 240, 256, 272, 288, 304,
                                      320, 336, 352, 368, 384, 400, 416, 432};
// std::vector<int32_t> testSizes_bmm = {128, 256, 512, 1024, 2048};
// std::vector<int32_t> testSizes_bmm = {
//     64,  128, 192, 256, 320, 384, 448, 512  ,
//     576  , 640  , 704  , 768  , 832  , 896  , 960  , 1024  };
// std::vector<int32_t> testSizes_bmm = {8, 16, 24, 32};

#ifdef BMM_BENCHMARK_FP32
TEST_CASE("benchmark testing bmm float&cudnn ") {
  for (auto size : testSizes_bmm) {
    int B = 32;
    int M = size;
    int N = size;
    int K = size;
    SUBCASE(
        ("test_size is :" + std::to_string(B * M * N * 4 / 1024 / 1024) + "MB")
            .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;
      b.title("bmm size :" + std::to_string(B * M * N * 4 / 1024 / 1024) +
              " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input0(B * M * K, 0.0f);
      std::vector<float> input1(B * K * N, 0.0f);
      for (int i = 0; i < B * M * K; i++) {
        input0[i] = rng();
      }
      for (int i = 0; i < B * K * N; i++) {
        input1[i] = rng();
      }

      std::vector<float> output(B * M * N, 0.0f);
      float value = 1.0f;
      auto i0_tensor =
          xhcl::tensor(handle, input0.data(), {1, B, M, K},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, B, M, N},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto i1_tensor =
          xhcl::tensor(handle, input1.data(), {1, B, K, N},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::fusion fusion(handle, xhcl::op_t::bmm, i0_tensor,
                                  i1_tensor, o_tensor);

      cublasHandle_t cublasHandle;
      (cublasCreate(&cublasHandle));
      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;
      // Scaling factors
      float alpha = 1.0;
      float beta = 0.0f;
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
      // 创建和设置输入和输出张量描述符
      // int cnt_cudnn = 0;
      b.run("bmm_cudnn_gpu_fp32", [&]() {
        // Call cuBLAS function for batched GEMM
        cublasGemmBatchedEx(
            cublasHandle, CUBLAS_OP_N,
            CUBLAS_OP_N,  // No transpose
            N, M, K,      // Matrix dimensions
            &alpha,       // Alpha
            reinterpret_cast<void**>(d_B_array), CUDA_R_32F, N,  // A
            reinterpret_cast<void**>(d_A_array), CUDA_R_32F, K,  // B
            &beta,                                               // Beta
            reinterpret_cast<void**>(d_C_array), CUDA_R_32F, N,  // C
            batchCount,            // Number of matrices in the batch
            CUDA_R_32F,            // Compute data type
            CUBLAS_GEMM_DEFAULT);  // Default algorithm
        // std::cout << "--------------\n" << std::endl;
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(output.data(), d_C, B * M * N * sizeof(float),
                           cudaMemcpyDeviceToHost));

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

      b.run("bmm_sycl_fp32", [&]() { fusion.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef BMM_BENCHMARK_FP16
TEST_CASE("benchmarck testing bmm half&cudnn ") {
  for (auto size : testSizes_bmm) {
    int B = 32;
    int M = size;
    int N = size;
    int K = size;
    SUBCASE(
        ("test_size is :" + std::to_string(B * M * N * 2 / 1024 / 1024) + "MB")
            .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;
      b.title("bmm size :" + std::to_string(B * M * N * 2 / 1024 / 1024) +
              " MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input0(B * M * K, 0.0f);
      std::vector<half> input1(B * K * N, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);

      std::vector<half> output(B * M * N, 0.0f);
      std::vector<half> compare_output(B * M * N, 0.0f);
      float value = 1.0f;
      auto i0_tensor =
          xhcl::tensor(handle, input0.data(), {1, B, M, K},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, B, M, N},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto i1_tensor =
          xhcl::tensor(handle, input1.data(), {1, B, K, N},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);

      xhcl::ops::fusion fusion(handle, xhcl::op_t::bmm, i0_tensor,
                                  i1_tensor, o_tensor);

      cublasHandle_t cublasHandle;
      (cublasCreate(&cublasHandle));
      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;
      // Scaling factors
      float alpha = 1.0;
      float beta = 0.0f;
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
      // 创建和设置输入和输出张量描述符
      // int cnt_cudnn = 0;
      b.run("bmm_cudnn_gpu_fp16", [&]() {
        // Call cuBLAS function for batched GEMM
        cublasGemmBatchedEx(
            cublasHandle, CUBLAS_OP_N,
            CUBLAS_OP_N,  // No transpose
            N, M, K,      // Matrix dimensions
            &alpha,       // Alpha
            reinterpret_cast<void**>(d_B_array), CUDA_R_16F, N,  // A
            reinterpret_cast<void**>(d_A_array), CUDA_R_16F, K,  // B
            &beta,                                               // Beta
            reinterpret_cast<void**>(d_C_array), CUDA_R_16F, N,  // C
            batchCount,            // Number of matrices in the batch
            CUDA_R_16F,            // Compute data type
            CUBLAS_GEMM_DEFAULT);  // Default algorithm
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(compare_output.data(), d_C, B * M * N * sizeof(half),
                           cudaMemcpyDeviceToHost));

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

      b.run("bmm_cudnn_sycl_fp16", [&]() { fusion.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

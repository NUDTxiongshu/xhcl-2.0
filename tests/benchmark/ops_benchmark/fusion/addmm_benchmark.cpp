#include "benchmark_common.hpp"

#define ADDMM_FP32
// #define ADDMM_FP16

extern int32_t warmup;
extern int32_t epochs;

/* for performance test */
std::vector<int32_t> testSizes_mm = {512,  768,  1024, 1280, 1536,
                                     1792, 2048, 2304, 2560, 2816,
                                     3072, 3328, 3584, 3840, 4096};

#ifdef ADDMM_FP32
TEST_CASE("testing addmm&cudnn NCHW") {
  for (auto size : testSizes_mm) {
    int M = size;
    int N = size;
    int K = size;
    SUBCASE(("test_size is :" + std::to_string(M * N * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;

      b.title("addmm size :" + std::to_string(M * N * 4 / 1024 / 1024) + " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input0(M * N, 0.0f);
      std::vector<float> input1(M * K, 0.0f);
      std::vector<float> input2(K * N, 0.0f);
      cpu_base::random_vector(input0);
      cpu_base::random_vector(input1);
      cpu_base::random_vector(input2);

      std::vector<float> output(M * N, 0.0f);

      auto i0_tensor =
          xhcl::tensor(handle, input0.data(), {1, 1, M, N},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, M, N},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto i1_tensor =
          xhcl::tensor(handle, input1.data(), {1, 1, M, K},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto i2_tensor =
          xhcl::tensor(handle, input2.data(), {1, 1, K, N},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::fusion fusion(handle, xhcl::op_t::addmm, i0_tensor,
                                  i1_tensor, i2_tensor, o_tensor);

      cudnnHandle_t cudnnHandle;
      cublasHandle_t cublasHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));
      (cublasCreate(&cublasHandle));
      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, M * K));

      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, M * N));
      float *d_input0 = nullptr, *d_input1 = nullptr, *d_input2 = nullptr,
            *d_output = nullptr;

      CUDA_CALL(cudaMalloc(&d_input0, M * N * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), M * N * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input1, M * K * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), M * K * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input2, N * K * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input2, input2.data(), N * K * sizeof(float),
                           cudaMemcpyHostToDevice));

      CUDA_CALL(cudaMalloc(&d_output, M * N * sizeof(float)));

      float alpha1 = 1.0f;
      float alpha2 = 0.0f;
      float beta = 0;

      b.run("addmm_cudnn_gpu_fp32", [&]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha1,
                      d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                      &beta, d_output, cuda_data_type, N);
        CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0,
                                  &alpha1, outputDesc, d_output));
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(output.data(), d_output, M * N * sizeof(float),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_input2));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));

      b.run("addmm_cudnn_sycl_fp32", [&]() { fusion.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef ADDMM_FP16
TEST_CASE("testing addmm&cudnn NCHW") {
  for (auto size : testSizes_mm) {
    int M = size;
    int N = size;
    int K = size;
    SUBCASE(("test_size is :" + std::to_string(M * N * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;

      b.title("addmm size :" + std::to_string(M * N * 4 / 1024 / 1024) + " MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input0(M * N, 0.0f);
      std::vector<half> input1(M * K, 0.0f);
      std::vector<half> input2(K * N, 0.0f);
      cpu_base::random_vector(input0);
      cpu_base::random_vector(input1);
      cpu_base::random_vector(input2);

      std::vector<half> output(M * N, 0.0f);

      auto i0_tensor =
          xhcl::tensor(handle, input0.data(), {1, 1, M, N},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, M, N},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto i1_tensor =
          xhcl::tensor(handle, input1.data(), {1, 1, M, K},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto i2_tensor =
          xhcl::tensor(handle, input2.data(), {1, 1, K, N},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);

      xhcl::ops::fusion fusion(handle, xhcl::op_t::addmm, i0_tensor,
                                  i1_tensor, i2_tensor, o_tensor);

      cudnnHandle_t cudnnHandle;
      cublasHandle_t cublasHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));
      (cublasCreate(&cublasHandle));
      auto cudnn_data_type = CUDNN_DATA_HALF;
      auto cuda_data_type = CUDA_R_16F;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, M * K));

      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, M * N));
      half *d_input0 = nullptr, *d_input1 = nullptr, *d_input2 = nullptr,
           *d_output = nullptr;

      CUDA_CALL(cudaMalloc(&d_input0, M * N * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input0, input0.data(), M * N * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input1, M * K * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input1, input1.data(), M * K * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_input2, K * N * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input2, input2.data(), K * N * sizeof(half),
                           cudaMemcpyHostToDevice));

      CUDA_CALL(cudaMalloc(&d_output, M * N * sizeof(half)));

      float alpha1 = 1.0f;
      float alpha2 = 0.0f;
      float beta = 0;

      b.run("addmm_cudnn_gpu_fp16", [&]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha1,
                      d_input2, cuda_data_type, N, d_input1, cuda_data_type, K,
                      &beta, d_output, cuda_data_type, N);
        CUDNN_CALL(cudnnAddTensor(cudnnHandle, &beta, inputDesc, d_input0,
                                  &alpha1, outputDesc, d_output));
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(output.data(), d_output, M * N * sizeof(half),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDA_CALL(cudaFree(d_input0));
      CUDA_CALL(cudaFree(d_input1));
      CUDA_CALL(cudaFree(d_input2));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));

      b.run("addmm_cudnn_sycl_fp16", [&]() { fusion.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

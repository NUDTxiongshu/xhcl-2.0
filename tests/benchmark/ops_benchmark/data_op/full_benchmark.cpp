#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing full fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("full size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      float value = 2.2f;
      void* value_t = static_cast<void*>(&value);
      std::vector<float> input(size, 0.0f);
      std::vector<float> compare_input(size, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP32, xhcl::format_tag::NCHW);

#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));

      auto cudnn_data_type = CUDNN_DATA_FLOAT;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      void* d_input;
      void* cu_value = &value;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(float)));

      b.run("full_cuda_gpu_fp32", [&]() {
        cudnnSetTensor(cudnnHandle, inputDesc, d_input, &cu_value);
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(input.data(), d_input, size * sizeof(float),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      CUDA_CALL(cudaFree(d_input));
#else
      b.run("full_cpu_fp32", [&]() { cpu_base::fill(compare_input, value); });
#endif
      b.run("full_sycl_fp32",
            [&]() { xhcl::full(handle, input_tensor, &value); });
      handle.sync();
    }
  }
}

TEST_CASE("testing full fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("full size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      half value = 2.2f;
      void* value_t = static_cast<void*>(&value);
      std::vector<half> input(size, 0.0f);
      std::vector<half> compare_input(size, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP16, xhcl::format_tag::NCHW);

#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));

      auto cudnn_data_type = CUDNN_DATA_HALF;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      void* d_input;
      void* cu_value = &value;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(half)));

      b.run("full_cuda_gpu_fp16", [&]() {
        cudnnSetTensor(cudnnHandle, inputDesc, d_input, &cu_value);
      });
      // 将结果复制回主机内存
      CUDA_CALL(cudaMemcpy(input.data(), d_input, size * sizeof(half),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      CUDA_CALL(cudaFree(d_input));
#else
      b.run("full_cpu_fp16", [&]() { cpu_base::fill(compare_input, value); });
#endif
      b.run("full_sycl_fp16",
            [&]() { xhcl::full(handle, input_tensor, &value); });
      handle.sync();
    }
  }
}

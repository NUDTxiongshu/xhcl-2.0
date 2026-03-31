#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing copy fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("copy size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 1.0f);
      std::vector<float> output(size, 0.0f);
      std::vector<float> compare_output(size, 1.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto output_tensor =
          xhcl::tensor(handle, output.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP32, xhcl::format_tag::NCHW);

#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

      auto cudnn_data_type = CUDNN_DATA_FLOAT;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      void *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_output, size * sizeof(float)));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));

      b.run("copy_cuda_gpu_fp32", [&]() {
        cudaMemcpy(d_output, d_input, size * sizeof(float),
                   cudaMemcpyDeviceToDevice);
      });

      CUDA_CALL(cudaMemcpy(output.data(), d_output, size * sizeof(float),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
#else
      b.run("copy_cpu_fp32", [&]() { cpu_base::copy(input, compare_output); });
#endif
      b.run("copy_sycl_fp32",
            [&]() { xhcl::copy(handle, input_tensor, output_tensor); });
      handle.sync();
    }
  }
}

TEST_CASE("testing copy fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("copy size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);
      std::vector<half> output(size, 0.0f);
      std::vector<half> compare_output(size, 1.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto output_tensor =
          xhcl::tensor(handle, output.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP16, xhcl::format_tag::NCHW);

#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));

      auto cudnn_data_type = CUDNN_DATA_HALF;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      void *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(half)));
      CUDA_CALL(cudaMalloc(&d_output, size * sizeof(half)));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));

      b.run("copy_cuda_gpu_fp16", [&]() {
        cudaMemcpy(d_output, d_input, size * sizeof(half),
                   cudaMemcpyDeviceToDevice);
      });

      CUDA_CALL(cudaMemcpy(output.data(), d_output, size * sizeof(half),
                           cudaMemcpyDeviceToHost));

      // 清理资源
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
#else
      b.run("copy_cpu_fp16", [&]() { cpu_base::copy(input, compare_output); });
#endif
      b.run("copy_sycl_fp16",
            [&]() { xhcl::copy(handle, input_tensor, output_tensor); });
      handle.sync();
    }
  }
}

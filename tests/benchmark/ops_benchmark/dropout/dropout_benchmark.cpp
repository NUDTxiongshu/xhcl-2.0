#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define DROPOUT_FP32
#define DROPOUT_FP16

#ifdef DROPOUT_FP32
TEST_CASE("testing dropout") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 0.0f);
      cpu_base::random_vector(input);

      double p = 0.5;
      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::ops::dropout dropout(handle, xhcl::op_t::forward,
                                    input_tensor, input_tensor, p);

#ifdef CUDNN_BENCHMARK
      double dropoutRate = p;
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      auto cudnn_data_type = CUDNN_DATA_FLOAT;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      float *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(float)));
      CUDA_CALL(cudaMalloc(&d_output, size * sizeof(float)));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));

      // 设置 Dropout 描述符
      cudnnDropoutDescriptor_t dropoutDesc;
      CUDNN_CALL(cudnnCreateDropoutDescriptor(&dropoutDesc));
      void* states = nullptr;  // 用于存储 Dropout 状态
      size_t stateSize = 0;
      // // 计算所需的状态大小并分配内存
      CUDNN_CALL(cudnnDropoutGetStatesSize(cudnnHandle, &stateSize));
      CUDA_CALL(cudaMalloc(&states, stateSize));

      // 假设使用 50% 的 Dropout 概率
      CUDNN_CALL(cudnnSetDropoutDescriptor(dropoutDesc, cudnnHandle,
                                           dropoutRate, states, stateSize, 1));

      void* ReserveStates = nullptr;  // 用于存储 Dropout 状态
      size_t ReserveStateSize = 0;
      CUDNN_CALL(cudnnDropoutGetReserveSpaceSize(inputDesc, &ReserveStateSize));
      CUDA_CALL(cudaMalloc(&ReserveStates, ReserveStateSize));

      // 执行 Dropout 前向操作
      b.run("dropout_cuda_gpu_fp32", [&]() {
        cudnnDropoutForward(cudnnHandle, dropoutDesc, inputDesc, d_input,
                            outputDesc, d_output, ReserveStates,
                            ReserveStateSize);
      });

      // 清理资源
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyDropoutDescriptor(dropoutDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif
#ifdef CPU_BENCHMARK
      b.run("dropout_cpu_fp32",
            [&]() { cpu_base::dropout(input, input, p); });
#endif
      b.run("dropout_sycl_fp32", [&]() { dropout.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef DROPOUT_FP16
TEST_CASE("testing dropout") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);
      cpu_base::random_vector(input);

      double p = 0.5;
      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP16,
                                          xhcl::format_tag::DEFAULT);
      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::ops::dropout dropout(handle, xhcl::op_t::forward,
                                    input_tensor, input_tensor, p);

#ifdef CUDNN_BENCHMARK
      double dropoutRate = p;
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      auto cudnn_data_type = CUDNN_DATA_HALF;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, 1, 1, 1, size));

      half *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&d_input, size * sizeof(half)));
      CUDA_CALL(cudaMalloc(&d_output, size * sizeof(half)));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));

      // 设置 Dropout 描述符
      cudnnDropoutDescriptor_t dropoutDesc;
      CUDNN_CALL(cudnnCreateDropoutDescriptor(&dropoutDesc));
      void* states = nullptr;  // 用于存储 Dropout 状态
      size_t stateSize = 0;
      // // 计算所需的状态大小并分配内存
      CUDNN_CALL(cudnnDropoutGetStatesSize(cudnnHandle, &stateSize));
      CUDA_CALL(cudaMalloc(&states, stateSize));

      // 假设使用 50% 的 Dropout 概率
      CUDNN_CALL(cudnnSetDropoutDescriptor(dropoutDesc, cudnnHandle,
                                           dropoutRate, states, stateSize, 1));

      void* ReserveStates = nullptr;  // 用于存储 Dropout 状态
      size_t ReserveStateSize = 0;
      CUDNN_CALL(cudnnDropoutGetReserveSpaceSize(inputDesc, &ReserveStateSize));
      CUDA_CALL(cudaMalloc(&ReserveStates, ReserveStateSize));

      // 执行 Dropout 前向操作
      b.run("dropout_cuda_gpu_fp16", [&]() {
        cudnnDropoutForward(cudnnHandle, dropoutDesc, inputDesc, d_input,
                            outputDesc, d_output, ReserveStates,
                            ReserveStateSize);
      });

      // 清理资源
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDNN_CALL(cudnnDestroyDropoutDescriptor(dropoutDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif
#ifdef CPU_BENCHMARK
      b.run("dropout_cpu_fp16",
            [&]() { cpu_base::dropout(input, input, p); });
#endif
      b.run("dropout_sycl_fp16", [&]() { dropout.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

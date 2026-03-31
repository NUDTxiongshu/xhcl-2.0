#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define REDUCEADD_FP32
#define REDUCEADD_FP16
#define REDUCEADD_INT8

#ifdef REDUCEADD_FP32
TEST_CASE("testing reduceadd fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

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
      std::vector<float> output(1, 0.0f);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::FP32,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceadd(handle, xhcl::op_t::reduce_add,
                                        input_tensor, output_tensor);

      std::vector<float> compare_output(1, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));

      cudnnTensorDescriptor_t input_desc, output_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&output_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, 1));

      float *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(float)));
      CUDA_CALL(cudaMalloc(&(d_output), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));

      // 归约描述符
      cudnnReduceTensorDescriptor_t reduce_desc;
      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      void *workspace = nullptr;
      size_t workspaceSize = 0;
      CUDNN_CALL(cudnnGetReductionWorkspaceSize(
          cudnn_handle, reduce_desc, input_desc, output_desc, &workspaceSize));
      CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("reduceadd_cudnn_gpu_fp32", [&]() {
        CUDNN_CALL(cudnnReduceTensor(
            cudnn_handle, reduce_desc, nullptr, 0, workspace, workspaceSize,
            &alpha, input_desc, d_input, &beta, output_desc, d_output));
      });
      cudaDeviceSynchronize();

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, 1 * sizeof(float),
                           cudaMemcpyDeviceToHost));

      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(workspace));
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(output_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
#endif
#ifdef CPU_BENCHMARK
      b.run("reduceadd_cpu", [&]() { cpu_base::reduceadd(input, output); });
#endif
      b.run("reduceadd_sycl_gpu_fp32", [&]() { reduceadd.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEADD_FP16
TEST_CASE("testing reduceadd fp16") {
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
      std::vector<half> input(size, 0.0f);
      std::vector<half> output(1, 0.0f);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP16,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::FP16,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceadd(handle, xhcl::op_t::forward,
                                        input_tensor, output_tensor);

      std::vector<half> compare_output(1, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));

      cudnnTensorDescriptor_t input_desc, output_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_HALF, 1, 1, 1, size));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&output_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_HALF, 1, 1, 1, 1));

      half *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(half)));
      CUDA_CALL(cudaMalloc(&(d_output), 1 * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));

      // 归约描述符
      cudnnReduceTensorDescriptor_t reduce_desc;
      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      void *workspace = nullptr;
      size_t workspaceSize = 0;
      CUDNN_CALL(cudnnGetReductionWorkspaceSize(
          cudnn_handle, reduce_desc, input_desc, output_desc, &workspaceSize));
      CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("reduceadd_cudnn_gpu_fp16", [&]() {
        CUDNN_CALL(cudnnReduceTensor(
            cudnn_handle, reduce_desc, nullptr, 0, workspace, workspaceSize,
            &alpha, input_desc, d_input, &beta, output_desc, d_output));
      });
      cudaDeviceSynchronize();

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, 1 * sizeof(half),
                           cudaMemcpyDeviceToHost));

      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(workspace));
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(output_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
#endif
#ifdef CPU_BENCHMARK
      b.run("reduceadd_cpu", [&]() { cpu_base::reduceadd(input, output); });
#endif
      b.run("reduceadd_sycl_gpu_fp16", [&]() { reduceadd.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEADD_INT8
TEST_CASE("testing reduceadd int8") {
  for (auto asize : testSizes) {
    auto size = asize * 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(int8_t));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("int8_t")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<int8_t> input(size, 0);
      std::vector<int8_t> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::INT8,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT8,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceadd(handle, xhcl::op_t::reduce_add,
                                        input_tensor, output_tensor);

      std::vector<int8_t> compare_output(1, 0);
#ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));

      cudnnTensorDescriptor_t input_desc, output_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_INT8, 1, 1, 1, size));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&output_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_INT8, 1, 1, 1, 1));

      int8_t *d_input, *d_output;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(int8_t)));
      CUDA_CALL(cudaMalloc(&(d_output), 1 * sizeof(int8_t)));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(int8_t),
                           cudaMemcpyHostToDevice));

      // 归约描述符
      cudnnReduceTensorDescriptor_t reduce_desc;
      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      void *workspace = nullptr;
      size_t workspaceSize = 0;
      CUDNN_CALL(cudnnGetReductionWorkspaceSize(
          cudnn_handle, reduce_desc, input_desc, output_desc, &workspaceSize));
      CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("reduceadd_cudnn_gpu_int8", [&]() {
        CUDNN_CALL(cudnnReduceTensor(
            cudnn_handle, reduce_desc, nullptr, 0, workspace, workspaceSize,
            &alpha, input_desc, d_input, &beta, output_desc, d_output));
      });
      cudaDeviceSynchronize();

      CUDA_CALL(cudaMemcpy(compare_output.data(), d_output, 1 * sizeof(int8_t),
                           cudaMemcpyDeviceToHost));

      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(workspace));
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(output_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
#endif
#ifdef CPU_BENCHMARK
      b.run("reduceadd_cpu", [&]() { cpu_base::reduceadd(input, output); });
#endif
      b.run("reduceadd_sycl_gpu_int8", [&]() { reduceadd.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

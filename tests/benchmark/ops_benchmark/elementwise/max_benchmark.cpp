#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define MAX_FP32
#define MAX_FP16

#ifdef MAX_FP32
TEST_CASE("testing max fp32") {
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
      std::vector<float> output(1, 0.0f);
      cpu_base::random_vector(input, 10);

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::elementwise max(handle, xhcl::op_t::max, input_tensor,
                                    input_tensor, output_tensor);

      std::vector<float> compare_output(1, 0.0f);
#ifdef CUDNN_BENCHMARK
      int row = 1;
      int col = size;
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::single_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_MAX, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("max_cuda_gpu_fp32", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });
      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(float), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("max_cpu_fp32", [&]() { cpu_base::max(input, compare_output); });
#endif
      b.run("max_sycl_gpu_fp32", [&]() { max.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef MAX_FP16
TEST_CASE("testing max fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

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
      cpu_base::random_vector(input, 10);

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::elementwise max(handle, xhcl::op_t::max, input_tensor,
                                    input_tensor, output_tensor);

      std::vector<half> compare_output(1, 0.0f);
#ifdef CUDNN_BENCHMARK
      int row = 1;
      int col = size;
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::single_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_MAX, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("max_cuda_gpu_fp16", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });
      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(half), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("max_cpu_fp16", [&]() { cpu_base::max(input, compare_output); });
#endif
      b.run("max_sycl_gpu_fp16", [&]() { max.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

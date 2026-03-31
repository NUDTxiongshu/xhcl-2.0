#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing mean_all_row fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("mean_all_row size :" + std::to_string(size))
          .unit("float")
          .warmup(warmup)
          .relative(true)
          .minEpochIterations(epochs);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 0.0f);
      cpu_base::random_vector(input, 10);

      // TODO(wangpei): multiple shape support
      int64_t row = 100;
      int64_t col = (size + row - 1) / row;
      std::vector<float> output(row, 0.0f);
      std::vector<float> compare_output(row, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, {1, row, col, 1}, xhcl::type::FP32,
                          xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, {row}, xhcl::type::FP32,
                                           xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::mean mean_alldims_row(handle, xhcl::op_t::all_dims_row,
                                          input_tensor, output_tensor);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::all_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_AVG, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("mean_all_row_cuda_gpu_fp32", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });

      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("mean_all_row_cpu_fp32",
            [&]() { cpu_base::mean_all_row(input, compare_output); });
#endif
      b.run("mean_all_row_sycl_gpu_fp32", [&]() { mean_alldims_row.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}

TEST_CASE("testing mean_all_row_fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("mean_all_row size :" + std::to_string(size))
          .unit("half")
          .warmup(warmup)
          .relative(true)
          .minEpochIterations(epochs);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      cpu_base::random_vector(input, 10);

      // TODO(wangpei): multiple shape support
      int64_t row = 100;
      int64_t col = (size + row - 1) / row;
      std::vector<half> output(row, 0.0f);
      std::vector<half> compare_output(row, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, {1, row, col, 1}, xhcl::type::FP16,
                          xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, {row}, xhcl::type::FP16,
                                           xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::mean mean_alldims_row(handle, xhcl::op_t::all_dims_row,
                                          input_tensor, output_tensor);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::all_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_AVG, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("mean_all_row_cuda_gpu_fp16", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });

      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);

#endif
#ifdef CPU_BENCHMARK
      b.run("mean_all_row_cpu_fp16",
            [&]() { cpu_base::mean_all_row(input, compare_output); });
#endif
      b.run("mean_all_row_sycl_gpu_fp16", [&]() { mean_alldims_row.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}

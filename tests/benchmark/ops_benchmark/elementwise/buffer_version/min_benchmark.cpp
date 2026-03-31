#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define MIN_FP32
#define MIN_FP16

#ifdef MIN_FP32
TEST_CASE("testing min fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("min size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 0.0f);
      cpu_base::random_vector(input, 10);

      std::vector<float> output(size, 0.0f);
      std::vector<float> compare_output(size, 0.0f);
      auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                              xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);

      auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      auto output_mem = xhcl::buffer(handle, output.data(), output_desc);

      xhcl::ops::elementwise::desc min_desc(
          handle, xhcl::elementwise_t::min, input_desc, output_desc);

      xhcl::ops::elementwise min(min_desc);
#ifdef CUDNN_BENCHMARK
      int row = 1;
      int col = size;
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::single_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_MIN, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("min_cuda_gpu_fp32", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });
      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(float), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("min_cpu_fp32", [&]() { cpu_base::min(input, compare_output); });
#endif
      b.run("min_sycl_gpu_fp32",
            [&]() { min.run(handle.getStream(0), input_mem, output_mem); });
      handle.sync();

      input_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

#ifdef MIN_FP16
TEST_CASE("testing min fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("min size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      cpu_base::random_vector(input, 10);

      std::vector<half> output(size, 0.0f);
      std::vector<half> compare_output(size, 0.0f);
      auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                              xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                               xhcl::format_tag::DEFAULT);

      auto input_mem = xhcl::buffer(handle, input.data(), input_desc);
      auto output_mem = xhcl::buffer(handle, output.data(), output_desc);

      xhcl::ops::elementwise::desc min_desc(
          handle, xhcl::elementwise_t::min, input_desc, output_desc);

      xhcl::ops::elementwise min(min_desc);
#ifdef CUDNN_BENCHMARK
      int row = 1;
      int col = size;
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, row, col, input.data(),
                                  cudnn_benchmark::mean_op::single_row);

      cudnnReduceTensorDescriptor_t reduce_desc;

      CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduce_desc));
      CUDNN_CALL(cudnnSetReduceTensorDescriptor(
          reduce_desc, CUDNN_REDUCE_TENSOR_MIN, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
          CUDNN_32BIT_INDICES));

      cudnn_benchmark::cudnn_workspace work_space;
      cudnn_benchmark::cudnn_workspace_init(cudnn_common, work_space,
                                            reduce_desc);

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;
      b.run("min_cuda_gpu_fp16", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });
      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(half), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("min_cpu_fp16", [&]() { cpu_base::min(input, compare_output); });
#endif
      b.run("min_sycl_gpu_fp16",
            [&]() { min.run(handle.getStream(0), input_mem, output_mem); });
      handle.sync();

      input_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

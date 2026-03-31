#include "benchmark_common.hpp"

#define IAMAX_BENCHMARK_FP32
// #define IAMAX_BENCHMARK_FP16

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#ifdef IAMAX_BENCHMARK_FP32
TEST_CASE("testing iamax_benchmark") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("iamax size :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
          .unit("float")
          .warmup(warmup)
          .relative(true)
          .minEpochIterations(epochs)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      while (input.size() < size) {
        input.push_back(rng() % 10);
      }

      // TODO(wangpei): multiple shape support
      int64_t row = 1;
      int64_t col = (size + row - 1) / row;
      std::vector<float> output(1, 0.0f);
      std::vector<float> compare_output(1, 0.0f);
      xhcl::dim dimension = 0;

      auto input_tensor =
          xhcl::tensor(handle, {1, row, col, 1}, xhcl::type::FP32,
                          xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::FP32,
                                           xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::iamax iamax(handle, xhcl::op_t::forward, input_tensor,
                                output_tensor);
#ifdef CUDNN_BENCHMARK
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
      b.run("iamax_cuda_gpu_fp32", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
      });

      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(float), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);

      b.run("iamax_gpu_fp32", [&]() { iamax.run(); });
#endif
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef IAMAX_BENCHMARK_FP16
TEST_CASE("testing iamax_benchmark") {
  for (auto size : testSizes) {
    // int size = 10;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("iamax size :" + std::to_string(size * 2 / 1024 / 1024) + "MB")
          .unit("half")
          .warmup(warmup)
          .relative(true)
          .minEpochIterations(epochs)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);
      // while (input.size() < size) {
      //   input.push_back(rng() % 10);
      // }
      // cpu_base::random_vector(input, 10);
      for (int i = 0; i < size; i++) {
        input[i] = static_cast<half>(static_cast<float>((1 + i) % 1000));
      }

      // TODO(wangpei): multiple shape support
      int64_t row = 1;
      int64_t col = (size + row - 1) / row;
      std::vector<int> output(1, 0);
      std::vector<half> compare_output(1, 0.0f);
      xhcl::dim dimension = 0;

      auto input_tensor =
          xhcl::tensor(handle, {1, row, col, 1}, xhcl::type::FP16,
                          xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT32,
                                           xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::iamax iamax(handle, xhcl::op_t::forward, input_tensor,
                                output_tensor);
#ifdef CUDNN_BENCHMARK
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
      b.run("iamax_cuda_gpu_fp16", [&]() {
        cudnn_benchmark::mean(cudnn_common, reduce_desc, work_space, &alpha,
                              &beta);
                              cudaDeviceSynchronize();
      });
      CUDA_CALL(cudaMemcpy(compare_output.data(), cudnn_common.d_output,
                           1 * sizeof(half), cudaMemcpyDeviceToHost));
      cudnn_benchmark::cudnn_workspace_release(work_space);
      CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduce_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);

      b.run("iamax_sycl_gpu_fp16", [&]() {
        iamax.run();
        handle.sync();
      });
#endif
      // iamax.run();
      // xhcl::memcpy_d2h(output_tensor,output.data());
      // printf("output=%d,compare_output=%f,input=%f\n", output[0],
      //        static_cast<float>(compare_output[0]),
      //        static_cast<float>(input[output[0]]));

      handle.destroy();
    }
  }
}
#endif

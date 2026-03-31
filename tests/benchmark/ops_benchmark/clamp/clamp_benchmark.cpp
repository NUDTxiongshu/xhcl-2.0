#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing clamp fp32") {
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
      std::vector<float> input0(size, 0.0f);
      cpu_base::random_vector(input0);

      float upper = 50;
      float lower = 10;

      auto input0_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                        xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);

      xhcl::ops::clamp clamp(handle, xhcl::op_t::forward, input0_tensor,
                             input0_tensor, &lower, &upper);

#ifdef CUDNN_BENCHMARK
      std::vector<float> input_r(1, 0.0f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_FLOAT, 1, 1, 1, size));
      float *d_input, *d_input_r;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input, input0.data(), size * sizeof(float),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_input_r), 1 * sizeof(float)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r.data(), 1 * sizeof(float),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t op_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&op_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(op_desc, CUDNN_OP_TENSOR_SQRT,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));

      float alpha = 1.0f;  // 用于计算平均值
      float beta = 0.0f;

      b.run("tmp_clamp_cudnn_gpu_fp32", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, op_desc, &alpha, input_desc,
                                 d_input, &alpha, input_desc, d_input_r, &beta,
                                 input_desc, d_input));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(op_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_input_r));
#endif
#ifdef CPU_BENCHMARK
      b.run("clamp_cpu", [&]() { cpu_base::clamp(input0, lower, upper); });
#endif
      b.run("clamp_sycl_gpu_fp32", [&]() { clamp.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}

TEST_CASE("testing clamp fp16") {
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
      std::vector<half> input0(size, 0.0f);
      cpu_base::random_vector(input0);

      half upper = 50.0;
      half lower = 10.0;

      auto input0_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP16,
                                        xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);

      xhcl::ops::clamp clamp(handle, xhcl::op_t::forward, input0_tensor,
                             input0_tensor, &lower, &upper);

#ifdef CUDNN_BENCHMARK
      std::vector<half> input_r(1, 0.0f);
      cudnnHandle_t cudnn_handle;
      CUDNN_CALL(cudnnCreate(&cudnn_handle));
      cudnnTensorDescriptor_t input_desc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&input_desc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW,
                                            CUDNN_DATA_HALF, 1, 1, 1, size));
      half *d_input, *d_input_r;
      CUDA_CALL(cudaMalloc(&(d_input), size * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input, input0.data(), size * sizeof(half),
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&(d_input_r), 1 * sizeof(half)));
      CUDA_CALL(cudaMemcpy(d_input_r, input_r.data(), 1 * sizeof(half),
                           cudaMemcpyHostToDevice));

      cudnnOpTensorDescriptor_t op_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&op_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(op_desc, CUDNN_OP_TENSOR_SQRT,
                                            CUDNN_DATA_FLOAT,
                                            CUDNN_NOT_PROPAGATE_NAN));

      float alpha = 1.0f;  // 用于计算平均值
      float beta = 0.0f;

      b.run("tmp_clamp_cudnn_gpu_fp16", [&]() {
        CUDNN_CALL(cudnnOpTensor(cudnn_handle, op_desc, &alpha, input_desc,
                                 d_input, &alpha, input_desc, d_input_r, &beta,
                                 input_desc, d_input));
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(op_desc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(input_desc));
      CUDNN_CALL(cudnnDestroy(cudnn_handle));
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_input_r));
#endif
#ifdef CPU_BENCHMARK
      b.run("clamp_cpu", [&]() { cpu_base::clamp(input0, lower, upper); });
#endif
      b.run("clamp_sycl_gpu_fp16", [&]() { clamp.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}

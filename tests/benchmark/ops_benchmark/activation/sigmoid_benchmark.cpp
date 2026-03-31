#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define SIGMOID_FP32
#define SIGMOID_FP16

#ifdef SIGMOID_FP32
TEST_CASE("testing sigmoid fp32") {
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
      std::vector<float> output(size, 0.0f);
      cpu_base::random_vector(input, 10);

      xhcl::tensor input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      xhcl::tensor output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::activation sigmoid(handle, xhcl::op_t::sigmoid,
                                       input_tensor, output_tensor);

      std::vector<float> compare_dst(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_SIGMOID,  // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,   // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("sigmoid_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });

      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("sigmoid_cpu_fp32",
            [&]() { cpu_base::sigmoid(input, compare_dst); });
#endif
      b.run("sigmoid_sycl_gpu_fp32", [&]() { sigmoid.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef SIGMOID_FP16
TEST_CASE("testing sigmoid fp16") {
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
      std::vector<half> output(size, 0.0f);
      cpu_base::random_vector(input, 10);

      xhcl::tensor input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      xhcl::tensor output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::activation sigmoid(handle, xhcl::op_t::sigmoid,
                                       input_tensor, output_tensor);

      std::vector<half> compare_dst(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_SIGMOID,  // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,   // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("sigmoid_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });

      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("sigmoid_cpu_fp16",
            [&]() { cpu_base::sigmoid(input, compare_dst); });
#endif
      b.run("sigmoid_sycl_gpu_fp16", [&]() { sigmoid.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

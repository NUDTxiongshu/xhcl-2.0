#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define SQRT_FP32
#define SQRT_FP16

#ifdef SQRT_FP32
TEST_CASE("testing sqrt fp32") {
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

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::elementwise sqrt(handle, xhcl::op_t::sqrt, input_tensor,
                                     input_tensor, output_tensor);

      std::vector<float> compare_output(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input.data(),
                                  input.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_SQRT, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("sqrt_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("sqrt_cpu_fp32", [&]() { cpu_base::sqrt(input, compare_output); });
#endif
      b.run("sqrt_sycl_gpu_fp32", [&]() { sqrt.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef SQRT_FP16
TEST_CASE("testing sqrt fp16") {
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

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::elementwise sqrt(handle, xhcl::op_t::sqrt, input_tensor,
                                     input_tensor, output_tensor);

      std::vector<half> compare_output(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input.data(),
                                  input.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_SQRT, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("sqrt_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("sqrt_cpu_fp16", [&]() { cpu_base::sqrt(input, compare_output); });
#endif
      b.run("sqrt_sycl_gpu_fp16", [&]() { sqrt.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

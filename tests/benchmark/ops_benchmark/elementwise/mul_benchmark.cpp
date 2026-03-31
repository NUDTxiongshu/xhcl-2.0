#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define MUL_FP32
#define MUL_FP16
#define MUL_INT8

#ifdef MUL_FP32
TEST_CASE("testing mul fp32") {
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
      std::vector<float> input0(size, 0.0f);
      std::vector<float> input1(size, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);
      std::vector<float> output(size, 0.0f);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise mul(handle, xhcl::op_t::mul, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<float> compare_output(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("mul_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("mul_cpu_fp32",
            [&]() { cpu_base::mul(input0, input1, compare_output); });
#endif
      b.run("mul_sycl_gpu_fp32", [&]() { mul.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef MUL_FP16
TEST_CASE("testing mul fp16") {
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
      std::vector<half> input0(size, 0.0f);
      std::vector<half> input1(size, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);
      std::vector<half> output(size, 0.0f);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise mul(handle, xhcl::op_t::mul, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<half> compare_output(size, 0.0f);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("mul_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("mul_cpu_fp16",
            [&]() { cpu_base::mul(input0, input1, compare_output); });
#endif

      b.run("mul_sycl_gpu_fp16", [&]() { mul.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef MUL_INT8
TEST_CASE("testing mul int8") {
  for (auto asize : testSizes) {
    auto size = 2 * asize;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(int8_t));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("int8_t")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<int8_t> input0(size, 0);
      std::vector<int8_t> input1(size, 0);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);
      std::vector<int8_t> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT8, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT8, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT8, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise mul(handle, xhcl::op_t::mul, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<int8_t> compare_output(size, 0);
#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("mul_cudnn_gpu_int8", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#endif
#ifdef CPU_BENCHMARK
      b.run("mul_cpu_int8",
            [&]() { cpu_base::mul(input0, input1, compare_output); });
#endif

      b.run("mul_sycl_gpu_int8", [&]() { mul.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

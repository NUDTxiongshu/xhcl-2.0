#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define MINIMUM_FP32
#define MINIMUM_FP16

#ifdef MINIMUM_FP32
TEST_CASE("testing minimum fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("minimum size :" + std::to_string(size) + data_str)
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
      std::vector<float> compare_output(size, 0.0f);
      auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);
      auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);

      auto input0_mem = xhcl::buffer(handle, input0.data(), input0_desc);
      auto input1_mem = xhcl::buffer(handle, input1.data(), input1_desc);
      auto output_mem = xhcl::buffer(handle, output.data(), output_desc);

      xhcl::ops::elementwise::desc minimum_desc(
          handle, xhcl::elementwise_t::minimum, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise minimum(minimum_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MIN, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("minimum_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("minimum_cpu_fp32",
            [&]() { cpu_base::minimum(input0, input1, compare_output); });
#endif
      b.run("minimum_sycl_gpu_fp32", [&]() {
        minimum.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
      });
      handle.sync();

      input0_mem.free();
      input1_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

#ifdef MINIMUM_FP16
TEST_CASE("testing minimum fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("minimum size :" + std::to_string(size) + data_str)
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
      std::vector<half> compare_output(size, 0.0f);
      auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                               xhcl::format_tag::DEFAULT);
      auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                               xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                               xhcl::format_tag::DEFAULT);

      auto input0_mem = xhcl::buffer(handle, input0.data(), input0_desc);
      auto input1_mem = xhcl::buffer(handle, input1.data(), input1_desc);
      auto output_mem = xhcl::buffer(handle, output.data(), output_desc);

      xhcl::ops::elementwise::desc minimum_desc(
          handle, xhcl::elementwise_t::minimum, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise minimum(minimum_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MIN, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("minimum_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("minimum_cpu_fp16",
            [&]() { cpu_base::minimum(input0, input1, compare_output); });
#endif
      b.run("minimum_sycl_gpu_fp16", [&]() {
        minimum.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
      });
      handle.sync();

      input0_mem.free();
      input1_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

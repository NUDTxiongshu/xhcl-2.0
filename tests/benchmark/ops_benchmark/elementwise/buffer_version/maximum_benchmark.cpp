#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define MAXIMUM_FP32
#define MAXIMUM_FP16

#ifdef MAXIMUM_FP32
TEST_CASE("testing maximum fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("maximum size :" + std::to_string(size) + data_str)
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

      xhcl::ops::elementwise::desc maximum_desc(
          handle, xhcl::elementwise_t::maximum, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise maximum(maximum_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MAX, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("maximum_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("maximum_cpu_fp32",
            [&]() { cpu_base::maximum(input0, input1, compare_output); });
#endif
      b.run("maximum_sycl_gpu_fp32", [&]() {
        maximum.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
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

#ifdef MAXIMUM_FP16
TEST_CASE("testing maximum f16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("maximum size :" + std::to_string(size) + data_str)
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

      xhcl::ops::elementwise::desc maximum_desc(
          handle, xhcl::elementwise_t::maximum, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise maximum(maximum_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, input0.data(),
                                  input1.data());

      cudnnOpTensorDescriptor_t elementwise_desc;
      CUDNN_CALL(cudnnCreateOpTensorDescriptor(&elementwise_desc));
      CUDNN_CALL(cudnnSetOpTensorDescriptor(
          elementwise_desc, CUDNN_OP_TENSOR_MAX, CUDNN_DATA_FLOAT,
          CUDNN_NOT_PROPAGATE_NAN));

      float alpha1 = 1.0f;  // 用于计算平均值
      float alpha2 = 1.0f;
      float beta = 0.0f;

      b.run("maximum_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::elementwise(cudnn_common, elementwise_desc, &alpha1,
                                     &alpha2, &beta);
      });

      CUDNN_CALL(cudnnDestroyOpTensorDescriptor(elementwise_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("maximum_cpu_fp16",
            [&]() { cpu_base::maximum(input0, input1, compare_output); });
#endif
      b.run("maximum_sycl_gpu_fp16", [&]() {
        maximum.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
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

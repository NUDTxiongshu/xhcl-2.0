#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define RECIPROCAL_FP32
#define RECIPROCAL_FP16

#ifdef RECIPROCAL_FP32
TEST_CASE("testing reciprocal fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("reciprocal size :" + std::to_string(size) + data_str)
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

      xhcl::ops::elementwise::desc reciprocal_desc(
          handle, xhcl::elementwise_t::reciprocal, input_desc, output_desc);

      xhcl::ops::elementwise reciprocal(reciprocal_desc);

      b.run("reciprocal_cpu_fp32",
            [&]() { cpu_base::reciprocal(input, compare_output); });

      b.run("reciprocal_sycl_gpu_fp32", [&]() {
        reciprocal.run(handle.getStream(0), input_mem, output_mem);
      });
      handle.sync();

      input_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

#ifdef RECIPROCAL_FP16
TEST_CASE("testing reciprocal fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("reciprocal size :" + std::to_string(size) + data_str)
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

      xhcl::ops::elementwise::desc reciprocal_desc(
          handle, xhcl::elementwise_t::reciprocal, input_desc, output_desc);

      xhcl::ops::elementwise reciprocal(reciprocal_desc);

      b.run("reciprocal_cpu_fp16",
            [&]() { cpu_base::reciprocal(input, compare_output); });

      b.run("reciprocal_sycl_gpu_fp16", [&]() {
        reciprocal.run(handle.getStream(0), input_mem, output_mem);
      });
      handle.sync();

      input_mem.free();
      output_mem.free();

      handle.destroy();
    }
  }
}
#endif

#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define DIV_FP32
#define DIV_FP16

#ifdef DIV_FP32
TEST_CASE("testing div fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("div size :" + std::to_string(size) + data_str)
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

      for (int i = 0; i < size; i++) {
        if (input1[i] == 0.0f) {
          input1[i] = input1[i] + 0.01f;
        }
      }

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

      xhcl::ops::elementwise::desc div_desc(
          handle, xhcl::elementwise_t::div, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise div(div_desc);

      b.run("div_cpu_fp32",
            [&]() { cpu_base::div(input0, input1, compare_output); });

      b.run("div_sycl_gpu_fp32", [&]() {
        div.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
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

#ifdef DIV_FP16
TEST_CASE("testing div fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("div size :" + std::to_string(size) + data_str)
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

      for (int i = 0; i < size; i++) {
        if (input1[i] == 0.0f) {
          input1[i] = input1[i] + 0.01f;
        }
      }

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

      xhcl::ops::elementwise::desc div_desc(
          handle, xhcl::elementwise_t::div, input0_desc, input1_desc,
          output_desc);

      xhcl::ops::elementwise div(div_desc);

      b.run("div_cpu_fp16",
            [&]() { cpu_base::div(input0, input1, compare_output); });

      b.run("div_sycl_gpu_fp16", [&]() {
        div.run(handle.getStream(0), input0_mem, input1_mem, output_mem);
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

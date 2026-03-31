
#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int64_t> testSizes;

#define IAMAX_FP32
#define IAMAX_FP16

template <typename T>
void iamax_cpu(std::vector<T> &input, std::vector<int> &output) {
  T refer = static_cast<T>(-1000000.0f);
  int result = -1;
  size_t input_size = input.size();
  for (int i = 0; i < input_size; i++) {
    if (input[i] > refer) {
      result = i;
      refer = input[i];
    }
  }
  output[0] = result;
}

#ifdef IAMAX_FP32
TEST_CASE("testing iamax fp32") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      std::vector<float> input(size, 1.0f);
      std::vector<int> output(1, 0);
      std::vector<int> compare_output(1, 0);
      test_base::random_vector(input, 10000, 1);

      xhcl::handle handle;

      int i_size = input.size();

      auto i_tensor =
          xhcl::tensor(handle, input.data(), {1, i_size, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, 1, 1},
                          xhcl::type::INT32, xhcl::format_tag::NCHW);

      xhcl::ops::iamax iamax(handle, xhcl::op_t::forward, i_tensor,
                                o_tensor);

      iamax.run();
      handle.sync();
      iamax_cpu(input, compare_output);

      xhcl::memcpy_d2h(o_tensor, output.data());
      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<int>(compare_output, output, 0.0f));
      }

#ifdef BENCHMARK
      ankerl::nanobench::Bench b;

      std::string data_str = test_base::data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      b.run("iamx_cpu_fp32", [&]() { iamax_cpu(input, compare_output); });

      b.run("iamax_sycl_gpu_fp32", [&]() {
        iamax.run();
        handle.sync();
      });
#endif
      handle.destroy();
    }
  }
}
#endif

#ifdef IAMAX_FP16
TEST_CASE("testing iamax fp16") {
  for (int shape_idx = 0; shape_idx < testSizes.size(); shape_idx++) {
    auto asize = testSizes[shape_idx];
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      std::vector<half> input(size, 1.0f);
      std::vector<int> output(1, 0);
      std::vector<int> compare_output(1, 0);
      test_base::random_vector(input, 10000, 1);

      xhcl::handle handle;

      int i_size = input.size();

      auto i_tensor =
          xhcl::tensor(handle, input.data(), {1, i_size, 1, 1},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, 1, 1},
                          xhcl::type::INT32, xhcl::format_tag::NCHW);

      xhcl::ops::iamax iamax(handle, xhcl::op_t::forward, i_tensor,
                                o_tensor);

      iamax.run();
      handle.sync();
      iamax_cpu(input, compare_output);

      xhcl::memcpy_d2h(o_tensor, output.data());
      if (shape_idx == 0) {
        CHECK(test_base::ApproxEqual<int>(compare_output, output, 0.0f));
      }

#ifdef BENCHMARK
      ankerl::nanobench::Bench b;

      std::string data_str = test_base::data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      b.run("iamx_cpu_fp16", [&]() { iamax_cpu(input, compare_output); });

      b.run("iamax_sycl_gpu_fp16", [&]() {
        iamax.run();
        handle.sync();
      });
#endif
      handle.destroy();
    }
  }
}
#endif

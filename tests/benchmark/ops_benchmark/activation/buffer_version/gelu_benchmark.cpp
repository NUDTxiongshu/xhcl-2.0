#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing gelu fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> vec_src(size, 0.0f);
      cpu_base::random_vector(vec_src, 10);

      std::vector<float> vec_dst(size, 0.0f);
      std::vector<float> compare_dst(size, 0.0f);
      auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                              xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);

      auto src_mem = xhcl::buffer(handle, vec_src.data(), input_desc);
      auto dst_mem = xhcl::buffer(handle, vec_dst.data(), output_desc);

      xhcl::ops::activation::desc gelu_desc(handle, xhcl::op_t::gelu,
                                               input_desc, output_desc);

      xhcl::ops::activation gelu_forward(gelu_desc);

      b.run("gelu_cpu", [&]() { cpu_base::gelu(vec_src, compare_dst); });

      b.run("gelu_sycl_gpu_fp32",
            [&]() { gelu_forward.run(handle.getStream(0), src_mem, dst_mem); });
      handle.sync();

      src_mem.free();
      dst_mem.free();
      handle.destroy();
    }
  }
}

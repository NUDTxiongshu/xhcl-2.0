#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing tanh fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;
      b.title("tanh size :" + std::to_string(size))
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

      xhcl::ops::activation::desc tanh_desc(handle, xhcl::op_t::tanh,
                                               input_desc, output_desc);

      xhcl::ops::activation tanh_forward(tanh_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, vec_src.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_TANH,    // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("tanh_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });

      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("tanh_cpu_fp32", [&]() { cpu_base::tanh(vec_src, compare_dst); });
#endif
      b.run("tanh_sycl_gpu_fp32", [&]() {
        tanh_forward.run(handle.getStream(), src_mem, dst_mem);
        handle.sync();
      });

      src_mem.free();
      dst_mem.free();
      handle.destroy();
    }
  }
}

TEST_CASE("testing tanh fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;
      b.title("tanh size :" + std::to_string(size))
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> vec_src(size, 0.0f);
      cpu_base::random_vector(vec_src, 10);

      std::vector<half> vec_dst(size, 0.0f);
      std::vector<half> compare_dst(size, 0.0f);
      auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                              xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                               xhcl::format_tag::DEFAULT);

      auto src_mem = xhcl::buffer(handle, vec_src.data(), input_desc);
      auto dst_mem = xhcl::buffer(handle, vec_dst.data(), output_desc);

      xhcl::ops::activation::desc tanh_desc(handle, xhcl::op_t::tanh,
                                               input_desc, output_desc);

      xhcl::ops::activation tanh_forward(tanh_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, vec_src.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_TANH,    // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("tanh_cudnn_gpu", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });

      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("tanh_cpu", [&]() { cpu_base::tanh(vec_src, compare_dst); });
#endif
      b.run("tanh_sycl_gpu", [&]() {
        tanh_forward.run(handle.getStream(), src_mem, dst_mem);
        handle.sync();
      });

      src_mem.free();
      dst_mem.free();
      handle.destroy();
    }
  }
}

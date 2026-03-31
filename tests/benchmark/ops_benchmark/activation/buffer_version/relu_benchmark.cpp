#include "cudnn_benchmark.hpp"
#include "ops_benchmark.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing relu fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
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
      std::vector<float> vec_src;
      while (vec_src.size() < size) {
        vec_src.push_back(rng());
      }

      std::vector<float> vec_dst(size, 0.0f);
      std::vector<float> compare_dst(size, 0.0f);
      auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                              xhcl::format_tag::DEFAULT);
      auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                               xhcl::format_tag::DEFAULT);

      auto src_0_mem = xhcl::buffer(handle, vec_src.data(), input_desc);
      auto dst_mem = xhcl::buffer(handle, vec_dst.data(), output_desc);

      xhcl::ops::activation::desc relu_desc(handle, xhcl::op_t::relu,
                                               input_desc, output_desc);

      xhcl::ops::activation relu_forward(relu_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, vec_src.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_RELU,    // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("relu_cudnn_gpu_fp32", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });
      // CUDA_CALL(cudaDeviceSynchronize());
      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("relu_cpu_fp32", [&]() { cpu_base::relu(vec_src, compare_dst); });
#endif
      b.run("relu_sycl_gpu_fp32", [&]() {
        relu_forward.run(handle.getStream(), src_0_mem, dst_mem);
      });
      handle.sync();

      src_0_mem.free();
      dst_mem.free();
      handle.destroy();
    }
  }
}

TEST_CASE("testing relu fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(half));

      b.title("relu size :" + std::to_string(size) + data_str)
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

      auto src_0_mem = xhcl::buffer(handle, vec_src.data(), input_desc);
      auto dst_mem = xhcl::buffer(handle, vec_dst.data(), output_desc);

      xhcl::ops::activation::desc relu_desc(handle, xhcl::op_t::relu,
                                               input_desc, output_desc);

      xhcl::ops::activation relu_forward(relu_desc);

#ifdef CUDNN_BENCHMARK
      cudnn_benchmark::cudnn_common cudnn_common;
      cudnn_benchmark::cudnn_init(cudnn_common, 1, 1, 1, size, vec_src.data());

      cudnnActivationDescriptor_t activation_desc;
      CUDNN_CALL(cudnnCreateActivationDescriptor(&activation_desc));
      CUDNN_CALL(cudnnSetActivationDescriptor(
          activation_desc,
          CUDNN_ACTIVATION_RELU,    // 激活函数类型
          CUDNN_NOT_PROPAGATE_NAN,  // 不传播 NaN 值
          0.0));

      const float alpha = 1.0f;  // 用于计算平均值
      const float beta = 0.0f;

      b.run("relu_cudnn_gpu_fp16", [&]() {
        cudnn_benchmark::activation(cudnn_common, activation_desc, &alpha,
                                    &beta);
      });

      CUDNN_CALL(cudnnDestroyActivationDescriptor(activation_desc));
      cudnn_benchmark::cudnn_release(cudnn_common);
#else
      b.run("relu_cpu_fp16", [&]() { cpu_base::relu(vec_src, compare_dst); });
#endif
      b.run("relu_sycl_gpu_fp16", [&]() {
        relu_forward.run(handle.getStream(), src_0_mem, dst_mem);
      });
      handle.sync();

      src_0_mem.free();
      dst_mem.free();
      handle.destroy();
    }
  }
}

#include "benchmark_common.hpp"

// #define RMSNORMAL_FP16
#define RMSNORMAL_FP32

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<xhcl::dims> testSizes;

#ifdef RMSNORMAL_FP32
TEST_CASE("testing rmsnormal&cudnn NCHW") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("rmsnormal size :" + std::to_string(size * 4 / 1024 / 1024) +
              " MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      while (input.size() < size) {
        input.push_back(rng());
      }

      int64_t N = dimSize[0];
      std::vector<float> output(size, 0.0f);
      std::vector<float> compare_output(size, 0.0f);
      std::vector<float> gamma(size/N, 1.0f);
      std::vector<float> var(N, 0.0f);
      auto i_tensor =
          xhcl::tensor(handle, input.data(),
                          {dimSize[0], dimSize[1], dimSize[2], dimSize[3]},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(),
                          {dimSize[0], dimSize[1], dimSize[2], dimSize[3]},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {size/N, 1, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      float epsilon = 1e-5;
      xhcl::ops::normalization rms_normal(handle, xhcl::op_t::rms_norm,
                                      i_tensor, o_tensor, g_tensor, epsilon);

#ifdef NVIDIA_PLATFORM
      float* d_src=nullptr, *d_dst=nullptr, *d_gamma=nullptr;
      cudaMalloc(&d_src, size * sizeof(float));
      cudaMalloc(&d_dst, size * sizeof(float));
      cudaMalloc(&d_gamma, size/N * sizeof(float));
      cudaMemcpy(d_src, input.data(),
                      size * sizeof(float),
                      cudaMemcpyHostToDevice);
      cudaMemcpy(d_gamma, gamma.data(),
                      size/N * sizeof(float),
                      cudaMemcpyHostToDevice);
      b.run("rms_normal_cuda_fp32",
            [&]() { cuda_base::rmsnorm_cuda(d_src, d_gamma, d_dst, epsilon, N, size/N); });
#elif defined(AMD_PLATFORM)
      int C = size / N;
      float* d_src=nullptr, *d_dst=nullptr, *d_gamma=nullptr;
      hipMalloc(&d_src, size * sizeof(float));
      hipMalloc(&d_dst, size * sizeof(float));
      hipMalloc(&d_gamma, size/N * sizeof(float));
      hipMemcpy(d_src, input.data(),
                      size * sizeof(float),
                      hipMemcpyHostToDevice);
      hipMemcpy(d_gamma, gamma.data(),
                      size/N * sizeof(float),
                      hipMemcpyHostToDevice);
      b.run("rms_normal_rocm_fp32",
            [&]() { rocm_base::rmsnorm_rocm(d_src, d_gamma, d_dst, epsilon, N, C); });
      
      // hipMemcpy(expected_result.data(), d_dst, size * sizeof(float), hipMemcpyDeviceToHost);
#elif defined(INTEL_PLATFORM)
      b.run("rms_normal_oneapi_fp32",
            [&]() { oneapi_base::rmsnorm_oneapi(input.data(), gamma.data(), output.data(),
                epsilon, N, size / N); });
#else
      xhcl::dims adims{dimSize[0], dimSize[1], dimSize[2], dimSize[3]};
      b.run("rms_normal_cpu_fp32",
            [&]() { cpu_base::rms_normal(input, compare_output, gamma, var, xhcl::format_tag::NCHW, adims, epsilon); });
#endif

      b.run("rms_normal_sycl", [&](){ rms_normal.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef RMSNORMAL_FP16
TEST_CASE("testing rmsnormal&cudnn NCHW half") {
  for (auto dimSize : testSizes) {
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 2 / 1024 / 1024) + " MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("rmsnormal size :" + std::to_string(size * 2 / 1024 / 1024) +
              " MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      //   while (input.size() < size) {
      //     input.push_back(rng());
      //   }
      cpu_base::random_vector(input, 1);
      int64_t N = dimSize[0];
      std::vector<half> output(size, 0.0f);
      std::vector<half> compare_output(size, 0.0f);
      std::vector<float> gamma(size/N, 1.0f);
      std::vector<float> variance(N, 0.0f);
      auto i_tensor =
          xhcl::tensor(handle, input.data(),
                          {dimSize[0], dimSize[1], dimSize[2], dimSize[3]},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(),
                          {dimSize[0], dimSize[1], dimSize[2], dimSize[3]},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto g_tensor =
          xhcl::tensor(handle, gamma.data(), {size/N, 1, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      float epsilon = 1e-5;
      xhcl::ops::normalization rms_normal(handle, xhcl::op_t::rms_norm,
                                      i_tensor, o_tensor, g_tensor, epsilon);

#ifdef CPU_BENCHMARK
      b.run("rms_normal_cpu_fp32",
            [&]() { cpu_base::rms_normal(input, compare_output, gamma, var, xhcl::format_tag::NCHW, adims, epsilon); });
#endif

      b.run("rms_normal_sycl", [&]() { rms_normal.run(); });
      handle.sync();
      handle.destroy();
    }
  }
}
#endif


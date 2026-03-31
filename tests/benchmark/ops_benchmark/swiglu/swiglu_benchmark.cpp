#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define SWIGLU_FP32
// #define SWIGLU_FP16

#ifdef SWIGLU_FP32
TEST_CASE("testing swiglu fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size*size*4, sizeof(float));
      b.title("M/N/K: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      int64_t M = size;
      int64_t N = size;
      int64_t K = size;
      float beta = 1.0f;
      std::vector<float> input(M * K, 0.0f);
      std::vector<float> weight(K * N * 2, 0.0f);
      std::vector<float> bias(N * 2, 0.0f);

      cpu_base::random_vector(input, 1);
      cpu_base::random_vector(weight, 1);
      cpu_base::random_vector(bias, 1);

      std::vector<float> output(M * N, 0.0f);
      std::vector<float> expected_output(M * N, 0.0f);

      auto data_type = xhcl::type::FP32;
      auto input_tensor =
          xhcl::tensor(handle, input.data(), {1, 1, M, K}, data_type,
                          xhcl::format_tag::DEFAULT);
      auto weight_tensor =
          xhcl::tensor(handle, weight.data(), {1, 1, K, 2*N}, data_type,
                          xhcl::format_tag::DEFAULT);
      auto bias_tensor =
          xhcl::tensor(handle, bias.data(), {1, 1, 1, 2*N}, data_type,
                          xhcl::format_tag::DEFAULT);

      auto output_tensor =
          xhcl::tensor(handle, output.data(), {1, 1, M, N}, data_type,
                          xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::memcpy_h2d(weight.data(), weight_tensor);
      xhcl::memcpy_h2d(bias.data(), bias_tensor);
      xhcl::ops::swiglu swiglu(handle, xhcl::op_t::swiglu, input_tensor, weight_tensor, bias_tensor, output_tensor, beta);

#ifdef NVIDIA_PLATFORM
    float* d_input = nullptr;
    float* d_output = nullptr;
    float* d_weight = nullptr;
    float* d_bias = nullptr;
    cudaMalloc(&d_input, M * K * sizeof(float));
    cudaMalloc(&d_output, M * N * sizeof(float));
    cudaMalloc(&d_weight, K * N * 2 * sizeof(float));
    cudaMalloc(&d_bias, N * 2 * sizeof(float));

    cudaMemcpy(d_input, input.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weight, weight.data(), K * N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    b.run("swiglu_cuda_fp32", [&]() { cuda_base::swiglu_cuda(d_input, d_weight, d_bias, d_output, beta, M, N, K); });
    
    // cudaMemcpy(expected_output.data(), d_output, M * N * sizeof(float), cudaMemcpyDeviceToHost);
#else  
      b.run("swiglu_cpu_fp32", [&]() { cpu_base::swiglu(input, weight, bias, expected_output, beta, M, N, K); });
#endif
      b.run("swiglu_sycl_gpu_fp32", [&]() { swiglu.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
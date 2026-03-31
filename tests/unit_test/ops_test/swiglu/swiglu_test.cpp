#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 3
#define ACCUM_BASE 256
#define SWIGLU_FP32
// #define SWIGLU_FP16

template
void swiglu_test(std::vector<float>& input, std::vector<float>& weight, std::vector<float>& bias,
               std::vector<float>& output, float beta, int64_t M, int64_t N, int64_t K);
template
void swiglu_test(std::vector<half>& input, std::vector<half>& weight, std::vector<half>& bias,
               std::vector<half>& output, float beta, int64_t M, int64_t N, int64_t K);

template <typename T>
void swiglu_test(std::vector<T>& input, std::vector<T>& weight, std::vector<T>& bias,
               std::vector<T>& output, float beta, int64_t M, int64_t N, int64_t K) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before swiglu, input[" << i << "][" << j
                << "] = " << static_cast<float>(input[i * K + j]) << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < 2*N; j++) {
      std::cout << "before swiglu, weight[" << i << "][" << j
                << "] = " << weight[i * N + j] << std::endl;
    }
  }
    for (int j = 0; j < 2*N; j++) {
      std::cout << "before swiglu, bias[" << j
                << "] = " << bias[j] << std::endl;
    }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  
  auto data_type = xhcl::type::FP32;
  if (sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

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
  swiglu.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after swiglu, output[" << i << "][" << j
                << "] = " << static_cast<float>(output[i * N + j]) << std::endl;
    }
  }
#endif

  return;
}

#ifdef SWIGLU_FP32
TEST_CASE("-----swiglu_function_test") {
  printf("-----swiglu fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int32_t m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- swiglu float test size : %ld x %ld-----\n", m, n);
    int32_t M = m;
    int32_t N = n;
    int32_t K = k;
    float beta = 1.0f;
    std::vector<float> input(M * K, 0.0f);
    std::vector<float> weight(K * N * 2, 0.0f);
    std::vector<float> bias(N * 2, 0.0f);

    cpu_base::random_vector(input, 1);
    cpu_base::random_vector(weight, 1);
    cpu_base::random_vector(bias, 1);

    std::vector<float> output(M * N, 0.0f);
    std::vector<float> expected_output(M * N, 0.0f);

    swiglu_test(input, weight, bias, output, beta, M, N, K);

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

    cuda_base::swiglu_cuda(d_input, d_weight, d_bias, d_output, beta, M, N, K);
    
    cudaMemcpy(expected_output.data(), d_output, M * N * sizeof(float), cudaMemcpyDeviceToHost);
#else  
    cpu_base::swiglu(input, weight, bias, output, beta, M, N, K);
#endif

    CHECK(ApproxEqual<float>(expected_output, output, 1E-4));
  }
}
#endif

#ifdef SWIGLU_FP16
TEST_CASE("-----swiglu_function_test") {
  printf("-----swiglu fp16 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int64_t m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- swiglu float test size : %ld x %ld-----\n", m, n);
    int64_t M = m;
    int64_t N = n;
    int64_t K = k;
    float beta = 1.0f;
    std::vector<half> input(M * K, 0.0f);
    std::vector<half> weight(K * N * 2, 0.0f);
    std::vector<half> bias(N * 2, 0.0f);

    cpu_base::random_vector(input, 1);
    cpu_base::random_vector(weight, 1);
    cpu_base::random_vector(bias, 1);

    std::vector<half> output(M * N, 0.0f);
    std::vector<half> expected_output(M * N, 0.0f);

    swiglu_test(input, weight, bias, output, beta, M, N, K);

    cpu_base::swiglu(input, weight, bias, expected_output, beta, M, N, K);

    CHECK(ApproxEqual<half>(expected_output, output, 5E-2));
  }
}
#endif
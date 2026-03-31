#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 3
#define ACCUM_BASE 256

#define GEMM_FP32
// #define GEMM_FP16

template
void gemm_test(std::vector<float>& l_input, std::vector<float>& r_input,
               std::vector<float>& output, int64_t M, int64_t N, int64_t K);
template 
void gemm_test(std::vector<half>& l_input, std::vector<half>& r_input,
               std::vector<half>& output, int64_t M, int64_t N, int64_t K);

template <typename T>
void gemm_test(std::vector<T>& l_input, std::vector<T>& r_input,
               std::vector<T>& output, int64_t M, int64_t N, int64_t K) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before gemm, l_input[" << i << "][" << j
                << "] = " << static_cast<float>(l_input[i * K + j]) << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before gemm, r_input[" << i << "][" << j
                << "] = " << static_cast<float>(r_input[i * N + j]) << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif
  auto type = sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32;
  auto l_tensor =
      xhcl::tensor(handle, l_input.data(), {1, 1, M, K}, type,
                      xhcl::format_tag::NCHW);
  auto r_tensor =
      xhcl::tensor(handle, r_input.data(), {1, 1, K, N}, type,
                      xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {1, 1, M, N}, type,
                      xhcl::format_tag::NCHW);
  xhcl::memcpy_h2d(l_input.data(), l_tensor);
  xhcl::memcpy_h2d(r_input.data(), r_tensor);
  xhcl::ops::gemm gemm(handle, l_tensor, r_tensor, o_tensor);
  gemm.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after gemm, output[" << i << "][" << j
                << "] = " << static_cast<float>(output[i * N + j]) << std::endl;
    }
  }
#endif

  return;
}

#ifdef GEMM_FP32
TEST_CASE("-----gemm_function_test") {
  printf("-----gemm fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int64_t m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- gemm float test size : %ld x %ld-----\n", m, n);
    int64_t M = m;
    int64_t N = n;
    int64_t K = k;
    std::vector<float> l_input(M * K, 0.0f);
    std::vector<float> r_input(K * N, 0.0f);

    cpu_base::random_vector(l_input, 1);
    cpu_base::random_vector(r_input, 1);

    std::vector<float> output(M * N, 0.0f);
    std::vector<float> expected_output(M * N, 0.0f);

    gemm_test(l_input, r_input, output, M, N, K);

#ifdef NVIDIA_PLATFORM
    cuda_base::gemm_test(l_input, expected_output, r_input, M, N, K, false);
#else  
    cpu_base::gemm(l_input, r_input, expected_output, M, N, K);
#endif

    CHECK(ApproxEqual<float>(expected_output, output, 1E-4));
  }
}
#endif

#ifdef GEMM_FP16
TEST_CASE("-----gemm_function_test") {
  printf("-----gemm fp16 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int64_t m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- gemm half test size : %ld x %ld-----\n", m, n);
    int64_t M = m;
    int64_t N = n;
    int64_t K = k;
    std::vector<half> l_input(M * K, 0.0f);
    std::vector<half> r_input(K * N, 0.0f);

    cpu_base::random_vector(l_input, 1);
    cpu_base::random_vector(r_input, 1);

    std::vector<half> output(M * N, 0.0f);
    std::vector<half> expected_output(M * N, 0.0f);

    gemm_test(l_input, r_input, output, M, N, K);
#ifdef NVIDIA_PLATFORM
    cuda_base::gemm_test(l_input, expected_output, r_input, M, N, K, false);
#else  
    cpu_base::gemm(l_input, r_input, expected_output, M, N, K);
#endif
    CHECK(ApproxEqual<half>(expected_output, output, 5E-2));
  }
}
#endif
#include "doctest.h"
#include "ops_test.hpp"

template <>
void matmul_test(std::vector<float>& l_input, std::vector<float>& r_input,
                 std::vector<float>& output, int64_t M, int64_t N, int64_t K) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::cout << "before matmul, l_input[" << i << "][" << j
                << "] = " << l_input[i * K + j] << std::endl;
    }
  }
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "before matmul, r_input[" << i << "][" << j
                << "] = " << r_input[i * N + j] << std::endl;
    }
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto l_tensor =
      xhcl::tensor(handle, l_input.data(), {1, 1, M, K}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto r_tensor =
      xhcl::tensor(handle, r_input.data(), {1, 1, K, N}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {1, 1, M, N}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);

  xhcl::memcpy_h2d(l_input.data(), l_tensor);
  xhcl::memcpy_h2d(r_input.data(), r_tensor);

  xhcl::ops::matmul matmul_ts(handle, l_tensor, r_tensor, o_tensor);
  matmul_ts.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      std::cout << "after matmul, output[" << i << "][" << j
                << "] = " << output[i * N + j] << std::endl;
    }
  }
#endif

  return;
}

TEST_CASE("-----matmul_function_test") {
  printf("-----matmul float test-----\n");
  int64_t M = 512;
  int64_t N = 512;
  int64_t K = 512;
  std::vector<float> l_input(M * K, 0.0f);
  std::vector<float> r_input(K * N, 0.0f);

  cpu_base::random_vector(l_input, 1);
  cpu_base::random_vector(r_input, 1);

  std::vector<float> output(M * N, 0.0f);
  std::vector<float> expected_output(M * N, 0.0f);

  matmul_test(l_input, r_input, output, M, N, K);

  cpu_base::gemm(l_input, r_input, expected_output, M, N, K);

  CHECK(ApproxEqual<float>(expected_output, output, 1E-5));
}

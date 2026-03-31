#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 5
#define ACCUM_BASE 17
#define BATCH_BASE 8

#define BMM_TEST_FLOAT_CASE
// #define BMM_TEST_HALF_CASE

template void bmm_test(std::vector<float> &input0, std::vector<float> &input1,
                       std::vector<float> &output, xhcl::format_tag i_format,
                       int B, int M, int K, int N);
template void bmm_test(std::vector<half> &input0, std::vector<half> &input1,
                       std::vector<half> &output, xhcl::format_tag i_format,
                       int B, int M, int K, int N);

template <typename T>
void bmm_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, xhcl::format_tag i_format, int B, int M,
              int K, int N) {
  xhcl::handle handle;

  xhcl::dims i0_shape = {B, 1, M, K};
  xhcl::dims i1_shape = {B, 1, K, N};
  xhcl::dims o_shape = {B, 1, M, N};
  auto i0_tensor = xhcl::tensor(
      handle, input0.data(), i0_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto i1_tensor = xhcl::tensor(
      handle, input1.data(), i1_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), o_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);

  xhcl::ops::fusion bmm(handle, xhcl::op_t::bmm, i0_tensor, i1_tensor,
                        o_tensor);

  bmm.run();

  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after add, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef BMM_TEST_FLOAT_CASE
TEST_CASE("-----fusion_bmm_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_bmm fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    int b = BATCH_BASE * (i + 1), m = (ACCUM_BASE) * (i + 1),
        n = ACCUM_BASE * (i + 1) + 1, k = ACCUM_BASE * (i + 1);
    int A_size = b * m * k;
    int B_size = b * k * n;
    int C_size = b * m * n;
    printf("----- fusion_bmm float test size : %d*%d*%d x %d*%d*%d-----\n", b,
           m, k, b, k, n);

    std::vector<float> input0(A_size, 1.0f);
    std::vector<float> input1(B_size, 1.0f);
    std::vector<float> output(C_size, 0.0f);

    cpu_base::random_vector(input0, 100);
    cpu_base::random_vector(input1, 100);

    bmm_test(input0, input1, output, xhcl::format_tag::NCHW, b, m, k, n);

    std::vector<float> expected_result(C_size, 0.0f);

#ifdef NVIDIA_PLATFORM
    cuda_base::fusion_bmm_test<float>(input0.data(), input1.data(),
                                      expected_result.data(), b, m, n, k);
#else
    cpu_base::bmm(input0, input1, expected_result, b, m, n, k);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}
#endif

#ifdef BMM_TEST_HALF_CASE
TEST_CASE("-----fusion_bmm_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_bmm fp16 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    int b = BATCH_BASE * (i + 1), m = (ACCUM_BASE) * (i + 1),
        n = ACCUM_BASE * (i + 1) + 1, k = ACCUM_BASE * (i + 1);
    int A_size = b * m * k;
    int B_size = b * k * n;
    int C_size = b * m * n;
    printf("----- fusion_bmm half test size : %d*%d*%d x %d*%d*%d-----\n", b, m,
           k, b, k, n);

    std::vector<half> input0(A_size, 1.0f);
    std::vector<half> input1(B_size, 1.0f);
    std::vector<half> output(C_size, 0.0f);
    cpu_base::random_vector(input0, 10);
    cpu_base::random_vector(input1, 10);
    bmm_test(input0, input1, output, xhcl::format_tag::NCHW, b, m, k, n);

    std::vector<half> expected_result(C_size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);
#ifdef NVIDIA_PLATFORM
    cuda_base::fusion_bmm_test<half>(input0.data(), input1.data(),
                                     expected_result.data(), b, m, n, k);
#else
    cpu_base::bmm(input0, input1, expected_result, b, m, n, k);
#endif

    CHECK(ApproxEqual<half>(expected_result, output, 1E-2));
  }
}
#endif

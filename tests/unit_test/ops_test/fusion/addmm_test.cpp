#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 5
#define ACCUM_BASE 512

template void addmm_test(std::vector<float> &input0, std::vector<float> &input1,
                         std::vector<float> &input2, float *alpha, float *beta,
                         std::vector<float> &output, xhcl::format_tag format,
                         int M, int N, int K);
template void addmm_test(std::vector<half> &input0, std::vector<half> &input1,
                         std::vector<half> &input2, float *alpha, float *beta,
                         std::vector<half> &output, xhcl::format_tag format,
                         int M, int N, int K);

template <typename T>
void addmm_test(std::vector<T> &input0, std::vector<T> &input1,
                std::vector<T> &input2, float *alpha, float *beta,
                std::vector<T> &output, xhcl::format_tag format, int M, int N,
                int K) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0..size(); i++) {
    std::cout << "before addcmul, input0[" << i << "] = " << input0.[i] << "\t";
    std::cout << "before addcmul, input1[" << i << "] = " << input1.[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto i0_tensor = xhcl::tensor(
      handle, input0.data(), {1, 1, M, N},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, format);
  auto i1_tensor = xhcl::tensor(
      handle, input1.data(), {1, 1, M, K},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, format);
  auto i2_tensor = xhcl::tensor(
      handle, input2.data(), {1, 1, K, N},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, format);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), {1, 1, M, N},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, format);

  xhcl::ops::fusion addmm(handle, xhcl::op_t::addmm, i0_tensor, i1_tensor,
                          i2_tensor, o_tensor);

  addmm.run();

  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output..size(); i++) {
    std::cout << "after add, output[" << i << "] = " << output.[i] << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----fusion_addmm_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_addmm fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- fusion_addmm float test size : %d x %d-----\n", m, n);
    // printf("Times=%d inputSize = %d \n", i, size);
    std::vector<float> input0(size, 1.0f);
    std::vector<float> input1(m * k, 1.0f);
    std::vector<float> input2(k * n, 1.0f);
    std::vector<float> output(size, 0.0f);
    // for (int i = 0; i < (m * k); i++) {
    //   input1[i] = (i + 1) / 10.0f;
    // }
    // for (int i = 0; i < (size); i++) {
    //   input0[i] = i % 256 + 1;
    // }
    // for (int i = 0; i < (k * n); i++) {
    //   input2[i] = (i + 1) / 10.0f;
    // }

    cpu_base::random_vector(input0, 100);
    cpu_base::random_vector(input1, 100);
    cpu_base::random_vector(input2, 100);

    float alpha = 1.0f;
    float beta = 1.0f;
    addmm_test(input0, input1, input2, &alpha, &beta, output,
               xhcl::format_tag::NCHW, m, n, k);

    std::vector<float> expected_result(size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);
#ifdef NVIDIA_PLATFORM
    cuda_base::fusion_addmm_test(input0.data(), input1.data(), input2.data(),
                                 expected_result.data(), 1.0f, 1.0f, m, n, k);
#else
    cpu_base::gemm(input1, input2, expected_result, m, n, k);
    cpu_base::add(input0, expected_result, expected_result);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
  //}
}

#ifdef addmm_fp16_test
TEST_CASE("-----fusion_addmm_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_addmm fp16 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int m = ACCUM_BASE * (i + 1), k = ACCUM_BASE * (i + 1),
        n = ACCUM_BASE * (i + 1);
    int size = m * n;
    printf("----- fusion_addmm half test size : %d x %d-----\n", m, n);
    // printf("Times=%d inputSize = %d \n", i, size);
    std::vector<half> input0(size, 1.0f);
    std::vector<half> input1(m * k, 1.0f);
    std::vector<half> input2(k * n, 1.0f);
    std::vector<half> output(size, 0.0f);
    // for (int i = 0; i < (m * k); i++) {
    //   input1[i] = (i + 1) / 10.0f;
    // }
    // for (int i = 0; i < (size); i++) {
    //   input0[i] = i % 256 + 1;
    // }
    // for (int i = 0; i < (k * n); i++) {
    //   input2[i] = (i + 1) / 10.0f;
    // }

    cpu_base::random_vector(input0, 2);
    cpu_base::random_vector(input1, 2);
    cpu_base::random_vector(input2, 2);

    float alpha = 1.0f;
    float beta = 1.0f;
    addmm_test(input0, input1, input2, &alpha, &beta, output,
               xhcl::format_tag::NCHW, m, n, k);

    std::vector<half> expected_result(size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);
#ifdef NVIDIA_PLATFORM
    cuda_base::fusion_addmm_test(input0.data(), input1.data(), input2.data(),
                                 expected_result.data(), 1.0f, 1.0f, m, n, k);
#else
    cpu_base::gemm(input1, input2, expected_result, m, n, k);
    cpu_base::add(input0, expected_result, expected_result);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-2));
  }
  //}
}
#endif

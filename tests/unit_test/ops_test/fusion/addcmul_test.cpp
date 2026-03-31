#include "doctest.h"
#include "ops_test.hpp"

#define ADDCMUL_32DEMO
#define ADDCMUL_16DEMO

#define TEST_TIME 5

template void addcmul_test(std::vector<float> &input0,
                           std::vector<float> &input1,
                           std::vector<float> &input2, float *value,
                           std::vector<float> &output, int size);
template void addcmul_test(std::vector<half> &input0, std::vector<half> &input1,
                           std::vector<half> &input2, float *value,
                           std::vector<half> &output, int size);

template <typename T>
void addcmul_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &input2, float *value, std::vector<T> &output,
                  int size) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.size(); i++) {
    std::cout << "before addcmul, input0[" << i << "] = " << input0[i] << "\t";
    std::cout << "before addcmul, input1[" << i << "] = " << input1[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif
  xhcl::dims i0_shape = {size, 1, 1, 1};
  xhcl::dims i1_shape = {size, 1, 1, 1};
  xhcl::dims i2_shape = {size, 1, 1, 1};
  xhcl::dims o_shape = {size, 1, 1, 1};
  auto i_format = xhcl::format_tag::DEFAULT;
  auto i0_tensor = xhcl::tensor(
      handle, input0.data(), i0_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto i1_tensor = xhcl::tensor(
      handle, input1.data(), i1_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto i2_tensor = xhcl::tensor(
      handle, input2.data(), i2_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), o_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32, i_format);

  xhcl::ops::fusion addcmul(handle, xhcl::op_t::addcmul, i0_tensor, i1_tensor,
                            i2_tensor, o_tensor);

  addcmul.run();

  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after add, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef ADDCMUL_32DEMO
TEST_CASE("-----fusion_addcmul_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_addcmul fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    int size = cpu_base::random_1d_testsize(1024, 40960000);
    printf("----- fusion_addcmul float test size : %d -----\n", size);
    // printf("Times=%d inputSize = %d \n", i, size);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> input2(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0, 10, 1);
    cpu_base::random_vector(input1, 10, 1);
    cpu_base::random_vector(input2, 10, 1);

    float value = 1.0f;
    addcmul_test(input0, input1, input2, &value, output, size);

    std::vector<float> expected_result(size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);
// #ifdef NVIDIA_PLATFORM
//     cuda_base::fusion_addcmul_test(input0.data(), input1.data(), input2.data(),
//                                    expected_result.data(), 1.0f, size);
// #else
    std::vector<float> temp(size, 0.0f);
    cpu_base::mul(input1, input2, temp);
    cpu_base::add(input0, temp, expected_result);
// #endif

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
  //}
}
#endif

#ifdef ADDCMUL_16DEMO
TEST_CASE("-----fusion_addcmul_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_addcmul fp16 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    int size = cpu_base::random_1d_testsize(1024, 40960000);
    printf("----- fusion_addcmul half test size : %d -----\n", size);
    // printf("Times=%d inputSize = %d \n", i, size);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> input2(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0, 10, 1);
    cpu_base::random_vector(input1, 10, 1);
    cpu_base::random_vector(input2, 10, 1);

    float value = 1.0f;
    addcmul_test(input0, input1, input2, &value, output, size);

    std::vector<half> expected_result(size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);

// #ifdef NVIDIA_PLATFORM
//     cuda_base::fusion_addcmul_test(input0.data(), input1.data(), input2.data(),
//                                    expected_result.data(), 1.0f, size);
// #else
    std::vector<half> temp(size, 0.0f);
    cpu_base::mul(input1, input2, temp);
    cpu_base::add(input0, temp, expected_result);
// #endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-2));
  }
  //}
}
#endif

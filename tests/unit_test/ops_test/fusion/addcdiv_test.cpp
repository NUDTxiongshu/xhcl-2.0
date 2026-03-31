#include "doctest.h"
#include "ops_test.hpp"

#define ADDCDIV_DEMO32

template void addcdiv_test(std::vector<float> &input0,
                           std::vector<float> &input1,
                           std::vector<float> &input2, float *value,
                           std::vector<float> &output, int size);
template void addcdiv_test(std::vector<half> &input0, std::vector<half> &input1,
                           std::vector<half> &input2, float *value,
                           std::vector<half> &output, int size);

template <typename T>
void addcdiv_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &input2, float *value, std::vector<T> &output,
                  int size) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.size(); i++) {
    std::cout << "before addcdiv, input0[" << i << "] = " << input0[i] << "\t";
    std::cout << "before addcdiv, input1[" << i << "] = " << input1[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif
  xhcl::dims i0_shape = {1, 1, 1, size};
  xhcl::dims i1_shape = {1, 1, 1, size};
  xhcl::dims i2_shape = {1, 1, 1, size};
  xhcl::dims o_shape = {1, 1, 1, size};
  auto i0_tensor = xhcl::tensor(
      handle, input0.data(), i0_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::DEFAULT);
  auto i1_tensor = xhcl::tensor(
      handle, input1.data(), i1_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::DEFAULT);
  auto i2_tensor = xhcl::tensor(
      handle, input2.data(), i2_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::DEFAULT);
  auto o_tensor = xhcl::tensor(
      handle, output.data(), o_shape,
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::DEFAULT);

  xhcl::ops::fusion addcdiv(handle, xhcl::op_t::addcdiv, i0_tensor,
                               i1_tensor, i2_tensor, o_tensor);

  addcdiv.run();

  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after add, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef ADDCDIV_DEMO32
TEST_CASE("-----fusion_addcdiv_function_test") {
  // SUBCASE("add_forward") {
  printf("-----fusion_addcdiv fp32 test-----\n");
  int size = 10;
  for (size = 10; size <= 1000; size *= 10) {
    printf("-----fusion_addcdiv float size: %d-----\n", size);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> input2(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0, 10, 5);
    cpu_base::random_vector(input1, 10, 5);
    cpu_base::random_vector(input2, 10, 5);

    float value = 1.0f;
    addcdiv_test(input0, input1, input2, &value, output, size);

    std::vector<float> expected_result(size, 0.0f);
    // cpu_base::add(input0, input1, expected_result);

    cpu_base::fusion_addcdiv<float>(input0, input1, input2, expected_result,
                                    &value);
    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
  //}
}
#endif

// TEST_CASE("-----fusion_addcdiv_function_test") {
//   // SUBCASE("add_forward") {
//   printf("-----fusion_addcdiv fp16 test-----\n");
//   int size = 10;
//   for (int size = 10; size <= 1000; size *= 10) {
//     printf("fusion_addcdiv half size: %d\n", size);
//     std::vector<half> input0(size, 0.0f);
//     std::vector<half> input1(size, 0.0f);
//     std::vector<half> input2(size, 0.0f);
//     std::vector<half> output(size, 0.0f);

//     cpu_base::random_vector(input0, 10, 5);
//     cpu_base::random_vector(input1, 10, 5);
//     cpu_base::random_vector(input2, 10, 5);

//     auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
//                                              xhcl::format_tag::DEFAULT);
//     auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
//                                              xhcl::format_tag::DEFAULT);
//     auto input2_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
//                                              xhcl::format_tag::DEFAULT);
//     auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
//                                              xhcl::format_tag::DEFAULT);

//     auto input0_test = test_data<half>(input0_desc, input0);
//     auto input1_test = test_data<half>(input1_desc, input1);
//     auto input2_test = test_data<half>(input2_desc, input2);
//     auto output_test = test_data<half>(output_desc, output);
//     float value = 1.0f;
//     addcdiv_test(input0_test, input1_test, input2_test, &value, output_test);

//     std::vector<half> expected_result(size, 0.0f);
//     // cpu_base::add(input0, input1, expected_result);

//     cpu_base::fusion_addcdiv<half>(input0, input1, input2, expected_result,
//                                     &value);
//     CHECK(ApproxEqual<half>(expected_result, output, 1E-4));
//   }
//   //}
// }

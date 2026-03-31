#include "doctest.h"
#include "ops_test.hpp"

// #define CPU_COMPARE
#define TEST_TIME 1

#define MAXIMUM_LESS_FP32
#define MAXIMUM_MORE_FP32
#define MAXIMUM_LESS_FP16
#define MAXIMUM_MORE_FP16

template void maximum_test(test_data<float> &input0, test_data<float> &input1,
                           test_data<float> &output);
template void maximum_test(test_data<half> &input0, test_data<half> &input1,
                           test_data<half> &output);

template <typename T>
void maximum_test(test_data<T> &input0, test_data<T> &input1,
                  test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.vec_data.size(); i++) {
    std::cout << "before maximum, input0[" << i << "] = " << input0.vec_data[i]
              << "\t";
    std::cout << "before maximum, input1[" << i << "] = " << input1.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input0_mem =
      xhcl::buffer(handle, input0.vec_data.data(), input0.desc);
  auto input1_mem =
      xhcl::buffer(handle, input1.vec_data.data(), input1.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  xhcl::memcpy_h2d(input0.vec_data.data(), input0_mem);
  xhcl::memcpy_h2d(input1.vec_data.data(), input1_mem);

  xhcl::ops::elementwise::desc maximum_desc(
      handle, xhcl::elementwise_t::maximum, input0.desc, input1.desc,
      output.desc);

  xhcl::ops::elementwise maximum(maximum_desc);

  maximum.run(handle.getStream(), input0_mem, input1_mem, output_mem);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after maximum, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input0_mem.free();
  input1_mem.free();
  output_mem.free();

  handle.destroy();
}

#ifdef MAXIMUM_LESS_FP32
TEST_CASE("-----maximum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    do {
      size = 1;
      cpu_base::random_testsize(testSize);
      for (int i = 0; i < testSize.size(); i++) {
        size *= testSize[i];
      }
    } while (size >= 102400);
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----maximum fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);
    auto output_test = test_data<float>(output_desc, output);

    maximum_test(input0_test, input1_test, output_test);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::maximum(input0, input1, expected_result);
#else
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                 expected_result.data(), size,
                                 xhcl::op_t::maximum);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MAXIMUM_MORE_FP32
TEST_CASE("-----maximum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    do {
      size = 1;
      cpu_base::random_testsize(testSize);
      for (int i = 0; i < testSize.size(); i++) {
        size *= testSize[i];
      }
    } while (size < 102400);
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----maximum fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);
    auto output_test = test_data<float>(output_desc, output);

    maximum_test(input0_test, input1_test, output_test);

    std::vector<float> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::maximum(input0, input1, expected_result);
#else
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                 expected_result.data(), size,
                                 xhcl::op_t::maximum);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MAXIMUM_LESS_FP16
TEST_CASE("-----maximum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    do {
      size = 1;
      cpu_base::random_testsize(testSize);
      for (int i = 0; i < testSize.size(); i++) {
        size *= testSize[i];
      }
    } while (size >= 102400);
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----maximum fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);
    auto output_test = test_data<half>(output_desc, output);

    maximum_test(input0_test, input1_test, output_test);

    std::vector<half> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::maximum(input0, input1, expected_result);
#else
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                 expected_result.data(), size,
                                 xhcl::op_t::maximum);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MAXIMUM_MORE_FP16
TEST_CASE("-----maximum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    do {
      size = 1;
      cpu_base::random_testsize(testSize);
      for (int i = 0; i < testSize.size(); i++) {
        size *= testSize[i];
      }
    } while (size < 102400);
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----maximum fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);
    auto output_test = test_data<half>(output_desc, output);

    maximum_test(input0_test, input1_test, output_test);

    std::vector<half> expected_result(size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::maximum(input0, input1, expected_result);
#else
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                 expected_result.data(), size,
                                 xhcl::op_t::maximum);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif

#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define POW_LESS_FP32
#define POW_MORE_FP32
#define POW_LESS_FP16
#define POW_MORE_FP16

template void pow_test(test_data<float> &input0, test_data<float> &input1,
                       test_data<float> &output);
template void pow_test(test_data<half> &input0, test_data<half> &input1,
                       test_data<half> &output);

template <typename T>
void pow_test(test_data<T> &input0, test_data<T> &input1,
              test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.vec_data.size(); i++) {
    std::cout << "before pow, input0[" << i << "] = " << input0.vec_data[i]
              << "\t";
    std::cout << "before pow, input1[" << i << "] = " << input1.vec_data[i]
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

  xhcl::ops::elementwise::desc pow_desc(handle, xhcl::elementwise_t::pow,
                                           input0.desc, input1.desc,
                                           output.desc);

  xhcl::ops::elementwise pow(pow_desc);

  pow.run(handle.getStream(), input0_mem, input1_mem, output_mem);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after pow, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input0_mem.free();
  input1_mem.free();
  output_mem.free();

  handle.destroy();
}

#ifdef POW_LESS_FP32
TEST_CASE("-----pow_function_test") {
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
    printf("-----pow fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0, 5);
    cpu_base::random_vector(input1, 5);

    for (int i = 0; i < size; i++) {
      input0[i] = std::abs(input0[i]);
      input1[i] = std::abs(input1[i]);
      if (input0[i] == 0.0f && input1[i] == 0.0f) {
        input0[i] = 1.0f;
      }
    }

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);
    auto output_test = test_data<float>(output_desc, output);

    pow_test(input0_test, input1_test, output_test);

    std::vector<float> expected_result(size, 0.0f);
    cpu_base::pow(input0, input1, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}
#endif

#ifdef POW_MORE_FP32
TEST_CASE("-----pow_function_test") {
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
    printf("-----pow fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0, 5);
    cpu_base::random_vector(input1, 5);

    for (int i = 0; i < size; i++) {
      input0[i] = std::abs(input0[i]);
      input1[i] = std::abs(input1[i]);
      if (input0[i] == 0.0f && input1[i] == 0.0f) {
        input0[i] = 1.0f;
      }
    }

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);
    auto output_test = test_data<float>(output_desc, output);

    pow_test(input0_test, input1_test, output_test);

    std::vector<float> expected_result(size, 0.0f);
    cpu_base::pow(input0, input1, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}
#endif

#ifdef POW_LESS_FP16
TEST_CASE("-----pow_function_test") {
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
    printf("-----pow fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0, 5);
    cpu_base::random_vector(input1, 5);

    for (int i = 0; i < size; i++) {
      input0[i] = std::abs(input0[i]);
      input1[i] = std::abs(input1[i]);
      if (input0[i] == 0.0f && input1[i] == 0.0f) {
        input0[i] = 1.0f;
      }
    }

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);
    auto output_test = test_data<half>(output_desc, output);

    pow_test(input0_test, input1_test, output_test);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::pow(input0, input1, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-3));
  }
}
#endif

#ifdef POW_MORE_FP16
TEST_CASE("-----pow_function_test") {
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
    printf("-----pow fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0, 5);
    cpu_base::random_vector(input1, 5);

    for (int i = 0; i < size; i++) {
      input0[i] = std::abs(input0[i]);
      input1[i] = std::abs(input1[i]);
      if (input0[i] == 0.0f && input1[i] == 0.0f) {
        input0[i] = 1.0f;
      }
    }

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);
    auto output_test = test_data<half>(output_desc, output);

    pow_test(input0_test, input1_test, output_test);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::pow(input0, input1, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-3));
  }
}
#endif

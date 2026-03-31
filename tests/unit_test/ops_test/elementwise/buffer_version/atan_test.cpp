#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define ATAN_LESS_FP32
#define ATAN_MORE_FP32
#define ATAN_LESS_FP16
#define ATAN_MORE_FP16

template void atan_test(test_data<float> &input, test_data<float> &output);
template void atan_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void atan_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before atan, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input_mem = xhcl::buffer(handle, input.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  xhcl::memcpy_h2d(input.vec_data.data(), input_mem);

  xhcl::ops::elementwise::desc atan_desc(
      handle, xhcl::elementwise_t::atan, input.desc, output.desc);

  xhcl::ops::elementwise atan(atan_desc);

  atan.run(handle.getStream(), input_mem, output_mem);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after atan, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input_mem.free();
  output_mem.free();

  handle.destroy();
}

#ifdef ATAN_LESS_FP32
TEST_CASE("-----atan_function_test-----") {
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
    printf("-----atan fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);

    atan_test(input_test, output_test);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef ATAN_MORE_FP32
TEST_CASE("-----atan_function_test-----") {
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
    printf("-----atan fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);

    atan_test(input_test, output_test);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef ATAN_LESS_FP16
TEST_CASE("-----atan_function_test-----") {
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
    printf("-----atan fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    // input = 9.3593750000 has bug cpu&gpu all wrong.
    cpu_base::random_vector(input, 5);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<half>(input_desc, input);
    auto output_test = test_data<half>(output_desc, output);

    atan_test(input_test, output_test);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, input, 1E-6));
  }
}
#endif

#ifdef ATAN_MORE_FP16
TEST_CASE("-----atan_function_test-----") {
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
    printf("-----atan fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    // input = 9.3593750000 has bug cpu&gpu all wrong.
    cpu_base::random_vector(input, 5);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<half>(input_desc, input);
    auto output_test = test_data<half>(output_desc, output);

    atan_test(input_test, output_test);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, input, 1E-6));
  }
}
#endif

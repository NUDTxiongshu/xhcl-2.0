#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define MAX_FP32
#define MAX_FP16

template void max_test(test_data<float> &input, test_data<float> &output);
template void max_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void max_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before max, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input_mem = xhcl::buffer(handle, input.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  xhcl::memcpy_h2d(input.vec_data.data(), input_mem);

  xhcl::ops::elementwise::desc max_desc(handle, xhcl::elementwise_t::max,
                                           input.desc, output.desc);

  xhcl::ops::elementwise max(max_desc);

  max.run(handle.getStream(), input_mem, output_mem);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after max, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input_mem.free();
  output_mem.free();

  handle.destroy();
}

#ifdef MAX_FP32
TEST_CASE("-----max_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    auto size = 1;
    for (int i = 0; i < testSize.size(); i++) {
      size *= testSize[i];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----max fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input(size, 1.0f);
    std::vector<float> output(1, 0.0f);

    cpu_base::random_vector(input);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({1}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);

    max_test(input_test, output_test);

    std::vector<float> expected_result(1, 0.0f);

    cpu_base::max(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MAX_FP16
TEST_CASE("-----max_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    cpu_base::random_testsize(testSize);
    auto size = 1;
    for (int i = 0; i < testSize.size(); i++) {
      size *= testSize[i];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----max fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input(size, 0.0f);
    std::vector<half> output(1, 0.0f);

    cpu_base::random_vector(input);

    auto input_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({1}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<half>(input_desc, input);
    auto output_test = test_data<half>(output_desc, output);

    max_test(input_test, output_test);

    std::vector<half> expected_result(1, 0.0f);

    cpu_base::max(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif

#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

void bitwise_and_test(test_data<int>& input0, test_data<int>& input1,
                      test_data<int>& output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.vec_data.size(); i++) {
    std::cout << "before bitwise_and, input0[" << i
              << "] = " << input0.vec_data[i] << "\t";
    std::cout << "before bitwise_and, input1[" << i
              << "] = " << input1.vec_data[i] << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input0_mem =
      xhcl::buffer(handle, input0.vec_data.data(), input0.desc);
  auto input1_mem =
      xhcl::buffer(handle, input1.vec_data.data(), input1.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  xhcl::ops::elementwise::desc bitwise_and_desc(
      handle, xhcl::elementwise_t::bitwise_and, input0.desc, input1.desc,
      output.desc);

  xhcl::ops::elementwise bitwise_and(bitwise_and_desc);

  bitwise_and.run(handle.getStream(), input0_mem, input1_mem, output_mem);

  handle.sync();

  output_mem.dataTransfer(handle.getStream(), output.vec_data.data(),
                          xhcl::trans_direct::D2H);

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after bitwise_and, output[" << i
              << "] = " << output.vec_data[i] << std::endl;
  }
#endif

  input0_mem.free();
  input1_mem.free();
  output_mem.free();

  handle.destroy();
}

TEST_CASE("-----bitwise_and_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int i = 0; i < testSize.size(); i++) {
      size *= testSize[i];
    }
    float datasize =
        static_cast<float>(size) * sizeof(int) / (1024 * 1024 * 1024);
    printf("-----bitwise_and int32 test[elem_num: %d data_size: %fGB]-----\n",
           size, datasize);
    std::vector<int> input0(size, 0);
    std::vector<int> input1(size, 0);
    std::vector<int> output(size, 0);

    cpu_base::random_vector(input0, 10, -1, cpu_base::random_mode::normal);
    cpu_base::random_vector(input1, 10, -1, cpu_base::random_mode::normal);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::INT32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::INT32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::INT32,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<int>(input0_desc, input0);
    auto input1_test = test_data<int>(input1_desc, input1);
    auto output_test = test_data<int>(output_desc, output);

    bitwise_and_test(input0_test, input1_test, output_test);

    std::vector<int> expected_result(size, 0);

    cpu_base::bitwise_and(input0, input1, expected_result);

    CHECK(ApproxEqual<int>(expected_result, output, 0));
  }
}

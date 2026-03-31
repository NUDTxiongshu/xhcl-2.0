#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define EQ_LESS_FP32
#define EQ_MORE_FP32
#define EQ_LESS_FP16
#define EQ_MORE_FP16

template void eq_test(test_data<float> &input0, test_data<float> &input1,
                      xhcl::buffer::desc output_desc, bool output[]);
template void eq_test(test_data<half> &input0, test_data<half> &input1,
                      xhcl::buffer::desc output_desc, bool output[]);

template <typename T>
void eq_test(test_data<T> &input0, test_data<T> &input1,
             xhcl::buffer::desc output_desc, bool output[]) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.vec_data.size(); i++) {
    std::cout << "before eq, input0[" << i << "] = " << input0.vec_data[i]
              << "\t";
    std::cout << "before eq, input1[" << i << "] = " << input1.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input0_mem =
      xhcl::buffer(handle, input0.vec_data.data(), input0.desc);
  auto input1_mem =
      xhcl::buffer(handle, input1.vec_data.data(), input1.desc);
  auto output_mem = xhcl::buffer(handle, &output[0], output_desc);

  xhcl::memcpy_h2d(input0.vec_data.data(), input0_mem);
  xhcl::memcpy_h2d(input1.vec_data.data(), input1_mem);

  xhcl::ops::elementwise::desc eq_desc(handle, xhcl::elementwise_t::eq,
                                          input0.desc, input1.desc,
                                          output_desc);

  xhcl::ops::elementwise eq(eq_desc);

  eq.run(handle.getStream(), input0_mem, input1_mem, output_mem);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, &output[0]);

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.vec_data.size(); i++) {
    std::cout << "after eq, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  input0_mem.free();
  input1_mem.free();
  output_mem.free();

  handle.destroy();
}

#ifdef EQ_LESS_FP32
TEST_CASE("-----eq_function_test") {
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
    printf("-----eq fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::BOOL,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);

    eq_test(input0_test, input1_test, output_desc, output);

    std::vector<bool> expected_result(size, false);

    cpu_base::eq(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif

#ifdef EQ_MORE_FP32
TEST_CASE("-----eq_function_test") {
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
    printf("-----eq fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::BOOL,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<float>(input0_desc, input0);
    auto input1_test = test_data<float>(input1_desc, input1);

    eq_test(input0_test, input1_test, output_desc, output);

    std::vector<bool> expected_result(size, false);

    cpu_base::eq(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif

#ifdef EQ_LESS_FP16
TEST_CASE("-----eq_function_test") {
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
    printf("-----eq fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::BOOL,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);

    eq_test(input0_test, input1_test, output_desc, output);

    std::vector<bool> expected_result(size, false);

    cpu_base::eq(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif

#ifdef EQ_MORE_FP16
TEST_CASE("-----eq_function_test") {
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
    printf("-----eq fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    auto input0_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input1_desc = xhcl::buffer::desc({size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({size}, xhcl::type::BOOL,
                                             xhcl::format_tag::DEFAULT);

    auto input0_test = test_data<half>(input0_desc, input0);
    auto input1_test = test_data<half>(input1_desc, input1);

    eq_test(input0_test, input1_test, output_desc, output);

    std::vector<bool> expected_result(size, false);

    cpu_base::eq(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif

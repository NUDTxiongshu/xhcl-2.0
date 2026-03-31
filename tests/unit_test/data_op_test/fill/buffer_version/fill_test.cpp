#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CPU_COMPARE
#define FILL_FP32
#define FILL_FP16
#define FILL_INT32

template void fill_test(test_data<float> &input, float value, size_t count);
template void fill_test(test_data<half> &input, half value, size_t count);
template void fill_test(test_data<int> &input, int value, size_t count);

template <typename T>
void fill_test(test_data<T> &input, T value, size_t count) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before fill, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto src_0_mem = xhcl::buffer(handle, input.desc);

  xhcl::memcpy_h2d(input.vec_data.data(), src_0_mem);

  void *value_t = static_cast<void *>(&value);
  xhcl::fill(src_0_mem, value_t, count);

  handle.sync();

  xhcl::memcpy_d2h(src_0_mem, input.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "after fill, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
#endif

  src_0_mem.free();

  handle.destroy();
}

#ifdef FILL_FP32
TEST_CASE("-----fill_function_test fp32") {
  printf("-----fill fp32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();
    std::vector<float> input(total_size, 0.0f);

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto input_test = test_data<float>(input_desc, input);

    float value = 2.7f;
    size_t count = 10;
    fill_test(input_test, value, count);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::fill(expected_result, value, count);
#else
    /* use cudnn for check */
    cuda_base::fill_test(expected_result.data(), total_size, &value);
#endif
    CHECK(ApproxEqual<float>(expected_result, input));
  }
}
#endif

#ifdef FILL_FP16
TEST_CASE("-----fill_function_test fp16") {
  printf("-----fill fp16 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();
    std::vector<half> input(total_size, 0.0f);

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto input_test = test_data<half>(input_desc, input);

    half value = 2.3f;
    size_t count = 1;
    fill_test(input_test, value, count);

    std::vector<half> expected_result(total_size, 0.0f);
    cpu_base::fill(expected_result, value, count);

    CHECK(ApproxEqual<half>(expected_result, input));
  }
}
#endif

#ifdef FILL_INT32
TEST_CASE("-----fill_function_test int32") {
  printf("-----fill int32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();
    std::vector<int> input(total_size, 0);

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::INT32,
                                            xhcl::format_tag::DEFAULT);
    auto input_test = test_data<int>(input_desc, input);

    int value = 2;
    size_t count = 1;
    fill_test(input_test, value, count);

    std::vector<int> expected_result(total_size, 0);
    cpu_base::fill(expected_result, value, count);

    CHECK(ApproxEqual<int>(expected_result, input));
  }
}
#endif

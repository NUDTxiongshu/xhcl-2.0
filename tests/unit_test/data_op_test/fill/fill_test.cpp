#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CPU_COMPARE
#define FILL_FP32
#define FILL_FP16
#define FILL_INT32

template void fill_test(std::vector<float> &input, xhcl::dims shape,
                        float value, bool is_int);
template void fill_test(std::vector<half> &input, xhcl::dims shape,
                        half value, bool is_int);
template void fill_test(std::vector<int> &input, xhcl::dims shape, int value,
                        bool is_int);

template <typename T>
void fill_test(std::vector<T> &input, xhcl::dims shape, T value,
               bool is_int) {
  xhcl::handle handle;

  size_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  auto input_tensor =
      xhcl::tensor(handle, shape, data_type, xhcl::format_tag::NCHW);

  xhcl::fill(handle, input_tensor, &value);

  xhcl::memcpy_d2h(input_tensor, input.data());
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

    float value = 2.7f;
    std::vector<float> input(total_size, 0.0f);

    fill_test(input, tmp_vec, value);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::fill(expected_result, value);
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

    half value = 2.7f;
    std::vector<half> input(total_size, 0.0f);

    fill_test(input, tmp_vec, value);

    std::vector<half> expected_result(total_size, 0.0f);
    cpu_base::fill(expected_result, value);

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

    int value = 2;
    std::vector<int> input(total_size, 0);

    fill_test(input, tmp_vec, value, true);

    std::vector<int> expected_result(total_size, 0);
    cpu_base::fill(expected_result, value);

    CHECK(ApproxEqual<int>(expected_result, input));
  }
}
#endif

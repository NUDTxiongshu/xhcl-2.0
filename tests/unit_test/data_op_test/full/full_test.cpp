#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CPU_COMPARE
#define FULL_FP32
#define FULL_FP16
#define FULL_INT32

template void full_test(std::vector<float> &input, float *value, bool is_in);
template void full_test(std::vector<half> &input, half *value, bool is_int);
template void full_test(std::vector<int> &input, int *value, bool is_int);

template <typename T>
void full_test(std::vector<T> &input, T *value, bool is_int) {
  xhcl::handle handle;

  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  void *value_t = static_cast<void *>(value);
  auto input_tensor =
      xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(input.size())},
                   data_type, xhcl::format_tag::DEFAULT);

  xhcl::full(handle, input_tensor, value_t);

  handle.sync();

  xhcl::memcpy_d2h(input_tensor, input.data());
}

#ifdef FULL_FP32
TEST_CASE("-----full_function_test fp32") {
  printf("-----full fp32 test-----\n");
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
    float value = 2.7f;

    full_test(input, &value);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::fill(expected_result, value);
#else
    /* use cudnn for check */
    cuda_base::full_test(expected_result.data(), total_size, &value);
#endif
    CHECK(ApproxEqual<float>(expected_result, input));
  }
}
#endif

#ifdef FULL_FP16
TEST_CASE("-----full_function_test fp16") {
  printf("-----full fp16 test-----\n");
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
    half value = 2.3f;

    full_test(input, &value);

    std::vector<half> expected_result(total_size, 0.0f);
    cpu_base::fill(expected_result, value);

    CHECK(ApproxEqual<half>(expected_result, input));
  }
}
#endif

#ifdef FULL_INT32
TEST_CASE("-----full_function_test int32") {
  printf("-----full int32 test-----\n");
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
    int value = 2;

    full_test(input, &value);

    std::vector<int> expected_result(total_size, 0);
    cpu_base::fill(expected_result, value);

    CHECK(ApproxEqual<int>(expected_result, input));
  }
}
#endif

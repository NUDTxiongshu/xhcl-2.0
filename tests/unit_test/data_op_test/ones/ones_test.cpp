#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CPU_COMPARE
#define ONES_FP32
#define ONES_FP16
#define ONES_INT32

template void ones_test(std::vector<float> &input, bool is_in);
template void ones_test(std::vector<half> &input, bool is_int);
template void ones_test(std::vector<int> &input, bool is_int);

template <typename T>
void ones_test(std::vector<T> &input, bool is_int) {
  xhcl::handle handle;

  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  auto input_tensor =
      xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(input.size())},
                   data_type, xhcl::format_tag::DEFAULT);

  xhcl::ones(handle, input_tensor);

  handle.sync();

  xhcl::memcpy_d2h(input_tensor, input.data());
}

#ifdef ONES_FP32
TEST_CASE("-----ones_function_test fp32") {
  printf("-----ones fp32 test-----\n");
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

    ones_test(input);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::ones(expected_result);
#else
    /* use cudnn for check */
    cuda_base::ones_test(expected_result.data(), total_size);
#endif
    CHECK(ApproxEqual<float>(expected_result, input));
  }
}
#endif

#ifdef ONES_FP16
TEST_CASE("-----ones_function_test fp16") {
  printf("-----ones fp16 test-----\n");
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

    ones_test(input);

    std::vector<half> expected_result(total_size, 0.0f);
    cpu_base::ones(expected_result);

    CHECK(ApproxEqual<half>(expected_result, input));
  }
}
#endif

#ifdef ONES_INT32
TEST_CASE("-----ones_function_test int32") {
  printf("-----ones int32 test-----\n");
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

    ones_test(input, true);

    std::vector<int> expected_result(total_size, 0);
    cpu_base::ones(expected_result);

    CHECK(ApproxEqual<int>(expected_result, input));
  }
}
#endif

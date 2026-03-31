#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CPU_COMPARE
#define COPY_FP32
#define COPY_FP16
#define COPY_INT32

template void copy_test(std::vector<float> &input, std::vector<float> &output,
                        xhcl::dims shape, bool is_int);
template void copy_test(std::vector<half> &input, std::vector<half> &output,
                        xhcl::dims shape, bool is_int);
template void copy_test(std::vector<int> &input, std::vector<int> &output,
                        xhcl::dims shape, bool is_int);

template <typename T>
void copy_test(std::vector<T> &input, std::vector<T> &output,
               xhcl::dims shape, bool is_int) {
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
  auto output_tensor =
      xhcl::tensor(handle, shape, data_type, xhcl::format_tag::NCHW);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::copy(handle, input_tensor, output_tensor);

  xhcl::memcpy_d2h(output_tensor, output.data());
}

#ifdef COPY_FP32
TEST_CASE("-----copy_function_test fp32") {
  printf("-----copy fp32 test-----\n");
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
    std::vector<float> output(total_size, 0.0f);
    cpu_base::random_vector(input);

    copy_test(input, output, tmp_vec);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::copy(input, expected_result);
#else
    /* use cudnn for check */
    cuda_base::copy_test(input.data(), expected_result.data(), total_size);
#endif
    CHECK(ApproxEqual<float>(expected_result, input));
  }
}
#endif

#ifdef COPY_FP16
TEST_CASE("-----copy_function_test fp16") {
  printf("-----copy fp16 test-----\n");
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
    std::vector<half> output(total_size, 0.0f);
    cpu_base::random_vector(input);

    copy_test(input, output, tmp_vec);

    std::vector<half> expected_result(total_size, 0.0f);
#ifdef CPU_COMPARE
    cpu_base::copy(input, expected_result);
#else
    /* use cudnn for check */
    cuda_base::copy_test(input.data(), expected_result.data(), total_size);
#endif

    CHECK(ApproxEqual<half>(expected_result, input));
  }
}
#endif

#ifdef COPY_INT32
TEST_CASE("-----copy_function_test int32") {
  printf("-----copy int32 test-----\n");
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
    std::vector<int> output(total_size, 0);
    cpu_base::random_vector(input);

    copy_test(input, output, tmp_vec, true);

    std::vector<int> expected_result(total_size, 0);
#ifdef CPU_COMPARE
    cpu_base::copy(input, expected_result);
#else
    /* use cudnn for check */
    cuda_base::copy_test(input.data(), expected_result.data(), total_size);
#endif

    CHECK(ApproxEqual<int>(expected_result, input));
  }
}
#endif

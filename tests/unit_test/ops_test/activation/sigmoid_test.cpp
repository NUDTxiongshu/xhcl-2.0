#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;

// #define CPU_COMPARE
#define SIGMOID_FP32
#define SIGMOID_FP16

template void sigmoid_test(std::vector<float> &input,
                           std::vector<float> &output, bool is_int);
template void sigmoid_test(std::vector<half> &input, std::vector<half> &output,
                           bool is_int);

template <typename T>
void sigmoid_test(std::vector<T> &input, std::vector<T> &output, bool is_int) {
  xhcl::handle handle;

  size_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

  xhcl::tensor input_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                   xhcl::format_tag::DEFAULT);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                   xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::ops::activation sigmoid(handle, xhcl::op_t::sigmoid, input_tensor,
                                output_tensor);

  sigmoid.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef SIGMOID_FP32
TEST_CASE("-----sigmoid_function_test fp32") {
  printf("-----sigmoid fp32 test-----\n");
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
    cpu_base::random_vector(input, 1);

    sigmoid_test(input, output);

    std::vector<float> expected_result(total_size, 0.0f);
#ifdef NVIDIA_PLATFORM
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                               total_size, xhcl::op_t::sigmoid);
#else
    cpu_base::sigmoid(input, expected_result);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef SIGMOID_FP16
TEST_CASE("-----sigmoid_function_test fp16") {
  printf("-----sigmoid fp16 test-----\n");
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
    cpu_base::random_vector(input, 1);

    sigmoid_test(input, output);

    std::vector<half> expected_result(total_size, 0.0f);
#ifdef NVIDIA_PLATFORM
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                               total_size, xhcl::op_t::sigmoid);
    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
#else
    cpu_base::sigmoid(input, expected_result);
    CHECK(ApproxEqual<half>(expected_result, output, 1E-2));
#endif
  }
}
#endif

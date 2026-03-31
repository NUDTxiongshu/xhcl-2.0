#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define UPSAMPLING_NEAREST_2D_FP32
#define UPSAMPLING_NEAREST_2D_FP16
#define UPSAMPLING_NEAREST_2D_INT32

template void upsample_nearest_2d_test(std::vector<float> &input,
                                         xhcl::dims input_shape,
                                         std::vector<float> &output,
                                         xhcl::dims output_shape,
                                         std::vector<int64_t> aim_HW,
                                         bool is_int);
template void upsample_nearest_2d_test(std::vector<half> &input,
                                         xhcl::dims input_shape,
                                         std::vector<half> &output,
                                         xhcl::dims output_shape,
                                         std::vector<int64_t> aim_HW,
                                         bool is_int);
template void upsample_nearest_2d_test(std::vector<int> &input,
                                         xhcl::dims input_shape,
                                         std::vector<int> &output,
                                         xhcl::dims output_shape,
                                         std::vector<int64_t> aim_HW,
                                         bool is_int);

template <typename T>
void upsample_nearest_2d_test(std::vector<T> &input,
                                xhcl::dims input_shape,
                                std::vector<T> &output,
                                xhcl::dims output_shape,
                                std::vector<int64_t> aim_HW, bool is_int) {
  xhcl::handle handle;

  size_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  auto input_tensor = xhcl::tensor(handle, input_shape, data_type,
                                      xhcl::format_tag::NCHW);
  auto output_tensor = xhcl::tensor(handle, output_shape, data_type,
                                       xhcl::format_tag::NCHW);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::upsample_nearest_2d(handle, input_tensor, output_tensor, aim_HW);

  xhcl::memcpy_d2h(output_tensor, output.data());
}

#ifdef UPSAMPLING_NEAREST_2D_FP32
TEST_CASE("-----upsample_nearest_2d_size_function_test fp32") {
  printf("-----upsample_nearest_2d aimHW fp32 test-----\n");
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

    std::vector<int64_t> aim_HW = {1024, 1024};
    std::vector<float> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    std::vector<int64_t> output_shape = tmp_vec;
    output_shape[2] = aim_HW[0];
    output_shape[3] = aim_HW[1];
    size_t output_size =
        output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3];
    std::vector<float> output(output_size, 0.0f);

    upsample_nearest_2d_test(input, tmp_vec, output, output_shape, aim_HW);

    std::vector<float> expected_result =
        cpu_base::upsample_nearest_2d(input, tmp_vec, aim_HW);

    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif

#ifdef UPSAMPLING_NEAREST_2D_FP16
TEST_CASE("-----upsample_nearest_2d_size_function_test fp16") {
  printf("-----upsample_nearest_2d aimHW fp16 test-----\n");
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

    std::vector<int64_t> aim_HW = {1024, 1024};
    std::vector<half> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    std::vector<int64_t> output_shape = tmp_vec;
    output_shape[2] = aim_HW[0];
    output_shape[3] = aim_HW[1];
    size_t output_size =
        output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3];
    std::vector<half> output(output_size, 0.0f);

    upsample_nearest_2d_test(input, tmp_vec, output, output_shape, aim_HW);

    std::vector<half> expected_result =
        cpu_base::upsample_nearest_2d(input, tmp_vec, aim_HW);

    CHECK(ApproxEqual<half>(expected_result, output));
  }
}
#endif

#ifdef UPSAMPLING_NEAREST_2D_INT32
TEST_CASE("-----upsample_nearest_2d_size_function_test int32") {
  printf("-----upsample_nearest_2d aimHW int32 test-----\n");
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

    std::vector<int64_t> aim_HW = {1024, 1024};
    std::vector<int> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    std::vector<int64_t> output_shape = tmp_vec;
    output_shape[2] = aim_HW[0];
    output_shape[3] = aim_HW[1];
    size_t output_size =
        output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3];
    std::vector<int> output(output_size, 0.0f);

    upsample_nearest_2d_test(input, tmp_vec, output, output_shape, aim_HW);

    std::vector<int> expected_result =
        cpu_base::upsample_nearest_2d(input, tmp_vec, aim_HW);

    CHECK(ApproxEqual<int>(expected_result, output));
  }
}
#endif

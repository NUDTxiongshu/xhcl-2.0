#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define INDEX_SELECT_FP32
#define INDEX_SELECT_FP16
#define INDEX_SELECT_INT32

template void index_select_test(std::vector<float> &input,
                                xhcl::dims input_shape,
                                std::vector<float> &output,
                                xhcl::dims output_shape, size_t dim,
                                std::vector<int64_t> index, bool is_int);
template void index_select_test(std::vector<half> &input,
                                xhcl::dims input_shape,
                                std::vector<half> &output,
                                xhcl::dims output_shape, size_t dim,
                                std::vector<int64_t> index, bool is_int);
template void index_select_test(std::vector<int> &input,
                                xhcl::dims input_shape,
                                std::vector<int> &output,
                                xhcl::dims output_shape, size_t dim,
                                std::vector<int64_t> index, bool is_int);

template <typename T>
void index_select_test(std::vector<T> &input, xhcl::dims input_shape,
                       std::vector<T> &output, xhcl::dims output_shape,
                       size_t dim, std::vector<int64_t> index, bool is_int) {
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

  xhcl::index_select(handle, input_tensor, output_tensor, dim, index);

  xhcl::memcpy_d2h(output_tensor, output.data());
}

#ifdef INDEX_SELECT_FP32
TEST_CASE("-----index_select_function_test fp32") {
  printf("-----index_select fp32 test-----\n");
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

    size_t dim = 1;
    std::vector<int64_t> index = {1, 2};

    auto output_dims = tmp_vec;
    output_dims[dim] = index.size();
    size_t output_size = 1;
    for (int j = 0; j < output_dims.size(); j++) {
      output_size *= output_dims[j];
    }
    std::vector<float> output(output_size, 0.0f);

    std::vector<float> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    index_select_test(input, tmp_vec, output, output_dims, dim, index);

    std::vector<float> expected_result =
        cpu_base::index_select(input, tmp_vec, dim, index);
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif

#ifdef INDEX_SELECT_FP16
TEST_CASE("-----index_select_function_test fp32") {
  printf("-----index_select fp16 test-----\n");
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

    size_t dim = 1;
    std::vector<int64_t> index = {1, 2};

    auto output_dims = tmp_vec;
    output_dims[dim] = index.size();
    size_t output_size = 1;
    for (int j = 0; j < output_dims.size(); j++) {
      output_size *= output_dims[j];
    }
    std::vector<half> output(output_size, 0.0f);

    std::vector<half> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    index_select_test(input, tmp_vec, output, output_dims, dim, index);

    std::vector<half> expected_result =
        cpu_base::index_select(input, tmp_vec, dim, index);
    CHECK(ApproxEqual<half>(expected_result, output));
  }
}
#endif

#ifdef INDEX_SELECT_INT32
TEST_CASE("-----index_select_function_test fp32") {
  printf("-----index_select int32 test-----\n");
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

    size_t dim = 1;
    std::vector<int64_t> index = {1, 2};

    auto output_dims = tmp_vec;
    output_dims[dim] = index.size();
    size_t output_size = 1;
    for (int j = 0; j < output_dims.size(); j++) {
      output_size *= output_dims[j];
    }
    std::vector<int> output(output_size, 0.0f);

    std::vector<int> input(total_size, 0.0f);
    cpu_base::random_vector(input);

    index_select_test(input, tmp_vec, output, output_dims, dim, index);

    std::vector<int> expected_result =
        cpu_base::index_select(input, tmp_vec, dim, index);
    CHECK(ApproxEqual<int>(expected_result, output));
  }
}
#endif

#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define ZEROS_BOOL

void zeros_bool_test(bool input[], int64_t size) {
  xhcl::handle handle;

  auto input_tensor = xhcl::tensor(handle, &input[0], {size}, xhcl::type::BOOL,
                                   xhcl::format_tag::DEFAULT);

  xhcl::zeros(handle, input_tensor);

  handle.sync();

  xhcl::memcpy_d2h(input_tensor, &input[0]);
}

#ifdef ZEROS_BOOL
TEST_CASE("-----zeros_function_test bool") {
  printf("-----zeros bool test-----\n");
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
    bool *input = static_cast<bool *>(malloc(sizeof(bool) * total_size));
    for (int i = 0; i < total_size; i++) {
      input[i] = true;
    }

    zeros_bool_test(input, total_size);

    std::vector<bool> expected_result(total_size, true);
    cpu_base::zeros(expected_result);

    std::vector<bool> input_v(total_size, false);
    for (int i = 0; i < total_size; i++) {
      input_v[i] = input[i];
    }

    CHECK(ApproxEqual<bool>(expected_result, input_v));
    free(input);
  }
}
#endif

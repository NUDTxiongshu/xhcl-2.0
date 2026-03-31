#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define FILL_BOOL

void fill_bool_test(xhcl::buffer::desc input_desc, bool input[], bool value,
                    size_t count) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input_desc.getSize(); i++) {
    std::cout << "before fill, input[" << i << "] = " << input[i] << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto src_0_mem = xhcl::buffer(handle, input_desc);

  xhcl::memcpy_h2d(&input[0], src_0_mem);

  void *value_t = static_cast<void *>(&value);
  xhcl::fill(src_0_mem, value_t, count);

  handle.sync();

  xhcl::memcpy_d2h(src_0_mem, &input[0]);

#ifdef TEST_DEBUG
  for (int i = 0; i < input_desc.getSize(); i++) {
    std::cout << "after fill, input[" << i << "] = " << input[i] << std::endl;
  }
#endif

  src_0_mem.free();

  handle.destroy();
}

#ifdef FILL_BOOL
TEST_CASE("-----fill_function_test bool") {
  printf("-----fill bool test-----\n");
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
      input[i] = false;
    }

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::BOOL,
                                            xhcl::format_tag::DEFAULT);

    bool value = true;
    size_t count = 1;
    fill_bool_test(input_desc, input, value, count);

    std::vector<bool> expected_result(total_size, false);
    cpu_base::fill(expected_result, value, count);

    std::vector<bool> input_v(total_size, false);
    for (int i = 0; i < total_size; i++) {
      input_v[i] = input[i];
    }

    CHECK(ApproxEqual<bool>(expected_result, input_v));
    free(input);
  }
}
#endif

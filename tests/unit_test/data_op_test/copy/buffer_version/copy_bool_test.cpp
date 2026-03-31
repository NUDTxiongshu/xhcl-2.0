#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define COPY_BOOL

void copy_bool_test(xhcl::buffer::desc input_desc, bool input[],
                    xhcl::buffer::desc output_desc, bool output[]) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input_desc.getSize(); i++) {
    std::cout << "before copy, input[" << i << "] = " << input[i] << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto src_0_mem = xhcl::buffer(handle, input_desc);
  auto dst_0_mem = xhcl::buffer(handle, output_desc);

  xhcl::memcpy_h2d(&input[0], src_0_mem);

  xhcl::copy(src_0_mem, dst_0_mem);

  handle.sync();

  xhcl::memcpy_d2h(dst_0_mem, &output[0]);

#ifdef TEST_DEBUG
  for (int i = 0; i < output_desc.getSize(); i++) {
    std::cout << "after copy, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  src_0_mem.free();
  dst_0_mem.free();

  handle.destroy();
}

#ifdef COPY_BOOL
TEST_CASE("-----copy_function_test bool") {
  printf("-----copy bool test-----\n");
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
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * total_size));
    for (int i = 0; i < total_size; i++) {
      input[i] = true;
      output[i] = false;
    }

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::BOOL,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::BOOL,
                                             xhcl::format_tag::DEFAULT);

    copy_bool_test(input_desc, input, output_desc, output);

    std::vector<bool> input_v(total_size, true);
    std::vector<bool> expected_result(total_size, false);
    cpu_base::copy(input_v, expected_result);

    std::vector<bool> output_v(total_size, false);
    for (int i = 0; i < total_size; i++) {
      output_v[i] = output[i];
    }

    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(input);
    free(output);
  }
}
#endif

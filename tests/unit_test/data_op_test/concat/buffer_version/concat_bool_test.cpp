#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;
extern xhcl::dim d;
extern xhcl::format_tag format;

// #define TEST_DEBUG
#define CONCAT_BOOL

#define DIM_0
// #define DIM_1
// #define DIM_2
// #define DIM_3

#ifdef CONCAT_BOOL
TEST_CASE("-----concat_function_test bool") {
  printf("-----concat bool test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    // int i = 0;
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    xhcl::handle handle;
    bool *input0 = static_cast<bool *>(malloc(sizeof(bool) * total_size));
    bool *input1 = static_cast<bool *>(malloc(sizeof(bool) * total_size * 2));
    bool *input2 = static_cast<bool *>(malloc(sizeof(bool) * total_size * 3));
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * total_size * 6));
    for (int j = 0; j < 6 * total_size; j++) {
      if (j < total_size) input0[j] = true;
      if (j < total_size * 2) input1[j] = true;
      if (j < total_size * 3) input2[j] = true;
      output[j] = false;
    }
    const size_t tensor_num = 3;

#ifdef DIM_0
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::BOOL, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0] * 2, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::BOOL, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0] * 3, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::BOOL, format);
#endif
#ifdef DIM_1
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::BOOL, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 2,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::BOOL, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 3,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::BOOL, format);
#endif
#ifdef DIM_2
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::BOOL, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 2, data_shape[i][3]},
                              xhcl::type::BOOL, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 3, data_shape[i][3]},
                              xhcl::type::BOOL, format);
#endif
#ifdef DIM_3
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::BOOL, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 2},
                              xhcl::type::BOOL, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 3},
                              xhcl::type::BOOL, format);
#endif

    auto src0_mem = xhcl::buffer(handle, input0_desc);
    auto src1_mem = xhcl::buffer(handle, input1_desc);
    auto src2_mem = xhcl::buffer(handle, input2_desc);

    xhcl::buffer *src_ptr[tensor_num] = {&src0_mem, &src1_mem, &src2_mem};

    xhcl::memcpy_h2d(&input0[0], *src_ptr[0]);
    xhcl::memcpy_h2d(&input1[0], *src_ptr[1]);
    xhcl::memcpy_h2d(&input2[0], *src_ptr[2]);
    xhcl::buffer dst_mem = xhcl::concat(handle, src_ptr, tensor_num, d);
    handle.sync();
    xhcl::memcpy_d2h(dst_mem, &output[0]);

    std::vector<bool> output_v(total_size * 6, false);
    for (int j = 0; j < total_size * 6; j++) {
      output_v[j] = output[j];
    }

    std::vector<bool> input0_v(total_size, true);
    std::vector<bool> input1_v(total_size * 2, true);
    std::vector<bool> input2_v(total_size * 3, true);

    std::vector<bool> tmp_result(total_size * 3, false);
    std::vector<bool> expected_result(total_size * 6, false);
    cpu_base::concat(input0_v, input1_v, tmp_result);
    cpu_base::concat(tmp_result, input2_v, expected_result);
    CHECK(ApproxEqual<bool>(expected_result, output_v));

    for (int j = 0; j < tensor_num; j++) {
      src_ptr[j]->free();
      src_ptr[j] = nullptr;
    }
    dst_mem.free();
    free(input0);
    free(input1);
    free(input2);
    free(output);
    handle.destroy();
  }
}
#endif

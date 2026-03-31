#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;
extern xhcl::dim d;
extern xhcl::format_tag format;

// #define OUTPUT_BUFFER

#define CONCAT_FP32
#define CONCAT_FP16
#define CONCAT_INT32

#define DIM_0
// #define DIM_1
// #define DIM_2
// #define DIM_3

#ifdef CONCAT_FP32
TEST_CASE("-----concat_function_test fp32") {
  printf("-----concat fp32 test-----\n");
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
    std::vector<float> input0(total_size, 1.0f);
    std::vector<float> input1(total_size * 2, 1.0f);
    std::vector<float> input2(total_size * 3, 1.0f);
    std::vector<float> output(total_size * 6, 0.0f);
    const size_t tensor_num = 3;

#ifdef DIM_0
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0] * 2, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0] * 3, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
#endif
#ifdef DIM_1
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 2,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 3,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
#endif
#ifdef DIM_2
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 2, data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 3, data_shape[i][3]},
                              xhcl::type::FP32, format);
#endif
#ifdef DIM_3
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 2},
                              xhcl::type::FP32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 3},
                              xhcl::type::FP32, format);
#endif

    auto src0_mem = xhcl::buffer(handle, input0_desc);
    auto src1_mem = xhcl::buffer(handle, input1_desc);
    auto src2_mem = xhcl::buffer(handle, input2_desc);

    xhcl::buffer* src_ptr[tensor_num] = {&src0_mem, &src1_mem, &src2_mem};

    xhcl::memcpy_h2d(input0.data(), *src_ptr[0]);
    xhcl::memcpy_h2d(input1.data(), *src_ptr[1]);
    xhcl::memcpy_h2d(input2.data(), *src_ptr[2]);

#ifdef OUTPUT_BUFFER
#ifdef DIM_0
    auto output_desc =
        xhcl::buffer::desc({data_shape[i][0] * 6, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto dst_mem = xhcl::buffer(handle, output_desc);
#endif
#ifdef DIM_1
    auto output_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 6,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto dst_mem = xhcl::buffer(handle, output_desc);
#endif
#ifdef DIM_2
    auto output_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 6, data_shape[i][3]},
                              xhcl::type::FP32, format);
    auto dst_mem = xhcl::buffer(handle, output_desc);
#endif
#ifdef DIM_3
    auto output_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 6},
                              xhcl::type::FP32, format);
    auto dst_mem = xhcl::buffer(handle, output_desc);
#endif
    xhcl::concat(handle, src_ptr, tensor_num, dst_mem, d);
#else
    xhcl::buffer dst_mem = xhcl::concat(handle, src_ptr, tensor_num, d);
    handle.sync();
#endif
    xhcl::memcpy_d2h(dst_mem, output.data());

    std::vector<float> tmp_result(total_size * 3, 0.0f);
    std::vector<float> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input0, input1, tmp_result);
    cpu_base::concat(tmp_result, input2, expected_result);
    CHECK(ApproxEqual<float>(expected_result, output));

    for (int j = 0; j < tensor_num; j++) {
      src_ptr[j]->free();
      src_ptr[j] = nullptr;
    }
    dst_mem.free();
    handle.destroy();
  }
}
#endif

#ifdef CONCAT_FP16
TEST_CASE("-----concat_function_test fp16") {
  printf("-----concat fp16 test-----\n");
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
    std::vector<half> input0(total_size, 1.0f);
    std::vector<half> input1(total_size * 2, 1.0f);
    std::vector<half> input2(total_size * 3, 1.0f);
    std::vector<half> output(total_size * 6, 0.0f);
    const size_t tensor_num = 3;

#ifdef DIM_0
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP16, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0] * 2, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP16, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0] * 3, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP16, format);
#endif
#ifdef DIM_1
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP16, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 2,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP16, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 3,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::FP16, format);
#endif
#ifdef DIM_2
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP16, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 2, data_shape[i][3]},
                              xhcl::type::FP16, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 3, data_shape[i][3]},
                              xhcl::type::FP16, format);
#endif
#ifdef DIM_3
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::FP16, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 2},
                              xhcl::type::FP16, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 3},
                              xhcl::type::FP16, format);
#endif

    auto src0_mem = xhcl::buffer(handle, input0_desc);
    auto src1_mem = xhcl::buffer(handle, input1_desc);
    auto src2_mem = xhcl::buffer(handle, input2_desc);

    xhcl::buffer* src_ptr[tensor_num] = {&src0_mem, &src1_mem, &src2_mem};

    xhcl::memcpy_h2d(input0.data(), *src_ptr[0]);
    xhcl::memcpy_h2d(input1.data(), *src_ptr[1]);
    xhcl::memcpy_h2d(input2.data(), *src_ptr[2]);
    xhcl::buffer dst_mem = xhcl::concat(handle, src_ptr, tensor_num, d);
    handle.sync();
    xhcl::memcpy_d2h(dst_mem, output.data());

    std::vector<half> tmp_result(total_size * 3, 0.0f);
    std::vector<half> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input0, input1, tmp_result);
    cpu_base::concat(tmp_result, input2, expected_result);
    CHECK(ApproxEqual<half>(expected_result, output));

    for (int j = 0; j < tensor_num; j++) {
      src_ptr[j]->free();
      src_ptr[j] = nullptr;
    }
    dst_mem.free();
    handle.destroy();
  }
}
#endif

#ifdef CONCAT_INT32
TEST_CASE("-----concat_function_test int32") {
  printf("-----concat int32 test-----\n");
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
    std::vector<int> input0(total_size, 1.0f);
    std::vector<int> input1(total_size * 2, 1.0f);
    std::vector<int> input2(total_size * 3, 1.0f);
    std::vector<int> output(total_size * 6, 0.0f);
    const size_t tensor_num = 3;

#ifdef DIM_0
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::INT32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0] * 2, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::INT32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0] * 3, data_shape[i][1],
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::INT32, format);
#endif
#ifdef DIM_1
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::INT32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 2,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::INT32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1] * 3,
                               data_shape[i][2], data_shape[i][3]},
                              xhcl::type::INT32, format);
#endif
#ifdef DIM_2
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::INT32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 2, data_shape[i][3]},
                              xhcl::type::INT32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2] * 3, data_shape[i][3]},
                              xhcl::type::INT32, format);
#endif
#ifdef DIM_3
    auto input0_desc =
        xhcl::buffer::desc(data_shape[i], xhcl::type::INT32, format);
    auto input1_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 2},
                              xhcl::type::INT32, format);
    auto input2_desc =
        xhcl::buffer::desc({data_shape[i][0], data_shape[i][1],
                               data_shape[i][2], data_shape[i][3] * 3},
                              xhcl::type::INT32, format);
#endif

    auto src0_mem = xhcl::buffer(handle, input0_desc);
    auto src1_mem = xhcl::buffer(handle, input1_desc);
    auto src2_mem = xhcl::buffer(handle, input2_desc);

    xhcl::buffer* src_ptr[tensor_num] = {&src0_mem, &src1_mem, &src2_mem};

    xhcl::memcpy_h2d(input0.data(), *src_ptr[0]);
    xhcl::memcpy_h2d(input1.data(), *src_ptr[1]);
    xhcl::memcpy_h2d(input2.data(), *src_ptr[2]);
    xhcl::buffer dst_mem = xhcl::concat(handle, src_ptr, tensor_num, d);
    handle.sync();
    xhcl::memcpy_d2h(dst_mem, output.data());

    std::vector<int> tmp_result(total_size * 3, 0.0f);
    std::vector<int> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input0, input1, tmp_result);
    cpu_base::concat(tmp_result, input2, expected_result);
    CHECK(ApproxEqual<int>(expected_result, output));

    for (int j = 0; j < tensor_num; j++) {
      src_ptr[j]->free();
      src_ptr[j] = nullptr;
    }
    dst_mem.free();
    handle.destroy();
  }
}
#endif

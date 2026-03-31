#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
// #define CPU_COMPARE
#define COPY_FP32
#define COPY_FP16
#define COPY_INT32

template void copy_test(test_data<float> &input, test_data<float> &output);
template void copy_test(test_data<half> &input, test_data<half> &output);
template void copy_test(test_data<int> &input, test_data<int> &output);

template <typename T>
void copy_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before copy, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto src_0_mem = xhcl::buffer(handle, input.desc);
  auto dst_0_mem = xhcl::buffer(handle, output.desc);

  xhcl::memcpy_h2d(input.vec_data.data(), src_0_mem);

  xhcl::copy(src_0_mem, dst_0_mem);

  handle.sync();

  xhcl::memcpy_d2h(dst_0_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after copy, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  src_0_mem.free();
  dst_0_mem.free();

  handle.destroy();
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

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);

    copy_test(input_test, output_test);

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

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<half>(input_desc, input);
    auto output_test = test_data<half>(output_desc, output);

    copy_test(input_test, output_test);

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

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::INT32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::INT32,
                                             xhcl::format_tag::DEFAULT);

    auto input_test = test_data<int>(input_desc, input);
    auto output_test = test_data<int>(output_desc, output);

    copy_test(input_test, output_test);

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

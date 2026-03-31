#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;

template void relu_test(test_data<float> &input, test_data<float> &output);
template void relu_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void relu_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before relu, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto src_0_mem = xhcl::buffer(handle, input.desc);
  auto dst_mem = xhcl::buffer(handle, output.vec_data.data(), output.desc);

  // src_0_mem.dataTransfer(handle.getStream(), input.vec_data.data(),
  //                        xhcl::trans_direct::H2D);
  xhcl::memcpy_h2d(input.vec_data.data(), src_0_mem);

  xhcl::ops::activation::desc relu_desc(handle, xhcl::op_t::relu,
                                           input.desc, output.desc);

  xhcl::ops::activation relu_forward(relu_desc);

  // now use cuda_impl
  relu_forward.run(handle.getStream(), src_0_mem, dst_mem);

  handle.sync();

  // dst_mem.dataTransfer(handle.getStream(), output.vec_data.data(),
  //                      xhcl::trans_direct::D2H);
  xhcl::memcpy_d2h(dst_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after relu, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  src_0_mem.free();
  dst_mem.free();

  handle.destroy();
}

TEST_CASE("-----relu_function_test fp32") {
  printf("-----relu fp32 test-----\n");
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

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);
    relu_test(input_test, output_test);

    std::vector<float> expected_result(total_size, 0.0f);
    // cpu_base::relu(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::relu);

    CHECK(ApproxEqual<float>(expected_result, output, input, 1E-6));
  }
}

TEST_CASE("-----relu_function_test fp16") {
  printf("-----relu fp16 test-----\n");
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

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP16,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP16,
                                             xhcl::format_tag::DEFAULT);
    auto input_test = test_data<half>(input_desc, input);
    auto output_test = test_data<half>(output_desc, output);
    relu_test(input_test, output_test);

    std::vector<half> expected_result(total_size, 0.0f);
    // cpu_base::relu(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::relu);

    CHECK(ApproxEqual<half>(expected_result, output, input, 1E-6));
  }
}

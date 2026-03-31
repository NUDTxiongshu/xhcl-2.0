#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;

template void gelu_test(test_data<float> &input, test_data<float> &output);
template void gelu_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void gelu_test(test_data<T>& input, test_data<T>& output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before gelu, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  /* used for test xhcl::full */
  auto input_mem = xhcl::buffer(handle, input.desc);
  /* ---------------------- */
  // auto input_mem = xhcl::full(handle, input.desc, 1.0f);
  /* ----------------------- */
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  // input_mem.dataTransfer(handle.getStream(), input.vec_data.data(),
  //                        xhcl::trans_direct::H2D);
  xhcl::memcpy_h2d(input.vec_data.data(), input_mem);

  xhcl::ops::activation::desc gelu_desc(
      handle, xhcl::op_t::gelu, input.desc, output.desc);

  xhcl::ops::activation gelu_forward(gelu_desc);

  gelu_forward.run(handle.getStream(), input_mem, output_mem);

  handle.sync();

  // output_mem.dataTransfer(handle.getStream(), output.vec_data.data(),
  //                         xhcl::trans_direct::D2H);

  /* used for test xhcl::fill */
  /* ---------------------------------- */
  // float value_f = 1.0f;
  // int value_i = 1;
  // bool value_b = true;
  // xhcl::fill(output_mem, value_f);
  /* ---------------------------------- */

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after gelu, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input_mem.free();
  output_mem.free();

  handle.destroy();
}

TEST_CASE("-----gelu_function_test fp32") {
  printf("-----gelu fp32 test-----\n");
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
    gelu_test(input_test, output_test);

    std::vector<float> expected_result(total_size, 0.0f);
    cpu_base::gelu(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}

TEST_CASE("-----gelu_function_test fp16") {
  printf("-----gelu fp16 test-----\n");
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
    gelu_test(input_test, output_test);

    std::vector<half> expected_result(total_size, 0.0f);
    cpu_base::gelu(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-3));
  }
}

#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;

template void tanh_test(test_data<float> &input, test_data<float> &output);
template void tanh_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void tanh_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before tanh, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  auto input_mem = xhcl::buffer(handle, input.desc);
  auto output_mem =
      xhcl::buffer(handle, output.vec_data.data(), output.desc);

  // input_mem.dataTransfer(handle.getStream(), input.vec_data.data(),
  //                        xhcl::trans_direct::H2D);
  xhcl::memcpy_h2d(input.vec_data.data(), input_mem);

  xhcl::ops::activation::desc tanh_desc(handle, xhcl::op_t::tanh,
                                           input.desc, output.desc);

  xhcl::ops::activation tanh_forward(tanh_desc);

  float alpha = 1.0f;
  float beta = 0.0f;
  tanh_forward.run(handle.getStream(), input_mem, output_mem, &alpha, &beta);

  handle.sync();

  xhcl::memcpy_d2h(output_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after tanh, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  input_mem.free();
  output_mem.free();

  handle.destroy();
}

TEST_CASE("-----tanh_function_test fp32") {
  printf("-----tanh fp32 test-----\n");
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
    std::vector<float> input(total_size, 1.0f);
    std::vector<float> output(total_size, 0.0f);

    cpu_base::random_vector(input, 1);

    auto input_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                            xhcl::format_tag::DEFAULT);
    auto output_desc = xhcl::buffer::desc({total_size}, xhcl::type::FP32,
                                             xhcl::format_tag::DEFAULT);
    auto input_test = test_data<float>(input_desc, input);
    auto output_test = test_data<float>(output_desc, output);
    tanh_test(input_test, output_test);

    std::vector<float> expected_result(total_size, 0.0f);
    // cpu_base::tanh(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::tanh);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}

TEST_CASE("-----tanh_function_test fp16") {
  printf("-----tanh fp16 test-----\n");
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
    tanh_test(input_test, output_test);

    std::vector<half> expected_result(total_size, 0.0f);
    // cpu_base::tanh(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::tanh);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}

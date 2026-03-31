#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<std::vector<int64_t>> data_shape;

template void sigmoid_test(test_data<float> &input, test_data<float> &output);
template void sigmoid_test(test_data<half> &input, test_data<half> &output);

template <typename T>
void sigmoid_test(test_data<T> &input, test_data<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before sigmoid, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  // Create src and dst memory descriptors.
  auto src_0_desc = input.desc;
  auto dst_desc = output.desc;

  // Create src memory objects.
  auto src_0_mem = xhcl::buffer(handle, src_0_desc);
  auto dst_mem = xhcl::buffer(handle, output.vec_data.data(), dst_desc);

  // src_0_mem.dataTransfer(handle.getStream(), input.vec_data.data(),
  //                        xhcl::trans_direct::H2D);
  xhcl::memcpy_h2d(input.vec_data.data(), src_0_mem);

  xhcl::ops::activation::desc sigmoid_desc(handle, xhcl::op_t::sigmoid,
                                              src_0_desc, dst_desc);

  xhcl::ops::activation sigmoid_forward(sigmoid_desc);

  float alpha = 1.0f;
  float beta = 0.0f;
  sigmoid_forward.run(handle.getStream(), src_0_mem, dst_mem, &alpha, &beta);

  handle.sync();

  // dst_mem.dataTransfer(handle.getStream(), output.vec_data.data(),
  //                      xhcl::trans_direct::D2H);
  xhcl::memcpy_d2h(dst_mem, output.vec_data.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after sigmoid, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  src_0_mem.free();
  dst_mem.free();

  handle.destroy();
}

TEST_CASE("-----sigmoid_function_test fp32") {
  printf("-----sigmoid fp32 test-----\n");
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
    sigmoid_test(input_test, output_test);

    std::vector<float> expected_result(total_size, 0.0f);
    // cpu_base::sigmoid(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::sigmoid);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}

TEST_CASE("-----sigmoid_function_test fp16") {
  printf("-----sigmoid fp16 test-----\n");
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
    sigmoid_test(input_test, output_test);

    std::vector<half> expected_result(total_size, 0.0f);
    // cpu_base::sigmoid(input, expected_result);
    /* use cudnn for check */
    cuda_base::activation_test(input.data(), expected_result.data(), 1, 1, 1,
                                total_size, xhcl::op_t::sigmoid);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}

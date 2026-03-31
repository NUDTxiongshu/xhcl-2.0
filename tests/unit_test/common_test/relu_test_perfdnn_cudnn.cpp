#include <iostream>

#include "xhcl/xhcl.hpp"

int main() {
  xhcl::handle handle;

  std::vector<float> vec_src{1.0, -1.0, 2.0, -2.0, 3.0};
  std::vector<float> vec_dst(1 * 5, 0.0f);
  auto input_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
  auto output_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                           xhcl::format_tag::DEFAULT);

  auto input_buffer = xhcl::buffer(handle, input_desc);
  auto output_buffer = xhcl::buffer(handle, output_desc);

  float alpha = 1.0f;
  float beta = 0.0f;

  xhcl::memcpy_h2d(vec_src.data(), input_buffer);

  xhcl::ops::activation::desc relu_desc(
      handle, xhcl::op_t::relu, input_desc, output_desc,
      &alpha, &beta);

  xhcl::ops::activation::desc gelu_desc_sycl(
      handle, xhcl::op_t::gelu, input_desc, output_desc);

  xhcl::ops::activation relu_forward(relu_desc);
  xhcl::ops::activation gelu_forward_sycl(gelu_desc_sycl);

  relu_forward.run(handle.getStream(), input_buffer, output_buffer, &alpha,
                   &beta);
  handle.sync();
  xhcl::memcpy_d2h(output_buffer, vec_dst.data());

  for (int i = 0; i < vec_dst.size(); i++) {
    std::cout << "after relu, output[" << i << "] = " << vec_dst[i]
              << std::endl;
  }

  gelu_forward_sycl.run(handle.getStream(), output_buffer, output_buffer,
                        &alpha, &beta);
  handle.sync();

  xhcl::memcpy_d2h(output_buffer, vec_dst.data());

  for (int i = 0; i < vec_dst.size(); i++) {
    std::cout << "after relu_sycl, output[" << i << "] = " << vec_dst[i]
              << std::endl;
  }

  input_buffer.free();
  output_buffer.free();

  handle.destroy();

  return 0;
}

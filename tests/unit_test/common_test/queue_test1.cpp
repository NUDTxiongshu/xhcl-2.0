#include <iostream>

#include "xhcl/xhcl.hpp"

int main() {
  xhcl::handle handle;

  xhcl::queue queue(handle);

  std::vector<float> vec_src{1.0, -1.0, 2.0, -2.0, 3.0};
  // std::vector<float> vec_src(5, 1.0f);
  std::vector<float> vec_dst(1 * 5, 0.0f);

  auto input_tensor = xhcl::tensor(handle, {1, 1, 1, 5}, xhcl::type::FP32,
                                      xhcl::format_tag::NCHW);
  auto output_tensor = xhcl::tensor(
      handle, {1, 1, 1, 5}, xhcl::type::FP32, xhcl::format_tag::NCHW);

  // xhcl::memcpy_h2d(vec_src.data(), input_tensor);

  float alpha = 1.0f;
  float beta = 0.0f;

  // cudnn
  xhcl::ops::activation_ts relu_forward(
      handle, xhcl::op_t::relu, input_tensor, output_tensor, &alpha, &beta);

  xhcl::ops::activation_ts gelu_forward(
      handle, xhcl::op_t::gelu, output_tensor, output_tensor, &alpha, &beta);

  queue.add_op(relu_forward);
  queue.add_op(gelu_forward);

  xhcl::memcpy_h2d(vec_src.data(), input_tensor);

  queue.run();

  xhcl::memcpy_d2h(output_tensor, vec_dst.data());

  for (int i = 0; i < vec_dst.size(); i++) {
    std::cout << "after gelu_sycl, output[" << i << "] = " << vec_dst[i]
              << std::endl;
  }

  // handle.destroy();

  return 0;
}

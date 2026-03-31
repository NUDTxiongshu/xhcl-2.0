#include <iostream>

#include "xhcl/xhcl.hpp"

int main() {
  xhcl::handle handle;

  std::vector<float> input{1.0, -1.0, 2.0, -2.0, 3.0};
  std::vector<float> output(5, 0.0f);

  auto input_tensor = xhcl::tensor(handle, {1, 1, 1, 5}, xhcl::type::FP32,
                                      xhcl::format_tag::NCHW);
  auto output_tensor = xhcl::tensor(
      handle, {1, 1, 1, 5}, xhcl::type::FP32, xhcl::format_tag::NCHW);

  float alpha = 1.0f;
  float beta = 0.0f;

  for (int i = 0; i < input.size(); i++) {
    std::cout << "before relu_sycl, input[" << i << "] = " << input[i]
              << std::endl;
  }
  xhcl::memcpy_h2d(input.data(), input_tensor);
  // cudnn API
  /*
   setOpdesc(&opDesc);
   xhcl::ops::activation_forward(handle, opDesc, xhcl::op_t::relu,
   input_tensor, output_tensor, &alpha, &beta);
 */
  // OneDNN API
  /*
    onednn::desc;
    onednn::primit primit;
    primit.run();
    xhcl::ops::activation_ts relu(handle, xhcl::op_t::relu, input_tensor,
                                    output_tensor, &alpha, &beta);
    relu.run();
  */
  /* DEPRECATED */
  xhcl::ops::activation_forward(handle, xhcl::op_t::relu, input_tensor,
                                   output_tensor, &alpha, &beta);
  xhcl::memcpy_d2h(output_tensor, output.data());
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after relu, output[" << i << "] = " << output[i] << std::endl;
  }
  xhcl::ops::activation_forward(handle, xhcl::op_t::gelu, output_tensor,
                                   output_tensor, &alpha, &beta);
  xhcl::memcpy_d2h(output_tensor, output.data());
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after gelu, output[" << i << "] = " << output[i] << std::endl;
  }

  return 0;
}

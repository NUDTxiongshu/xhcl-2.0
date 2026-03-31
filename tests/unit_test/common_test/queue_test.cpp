#include <iostream>

#include "xhcl/xhcl.hpp"

int main() {
  xhcl::handle handle;

  xhcl::queue queue(handle);

  std::vector<float> vec_src{1.0, -1.0, 2.0, -2.0, 3.0};
  std::vector<float> vec_dst(1 * 5, 0.0f);
  auto input_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
  auto output_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                           xhcl::format_tag::DEFAULT);

  auto input_buffer = xhcl::buffer(handle, input_desc);
  auto output_buffer = xhcl::buffer(handle, output_desc);

  xhcl::mem_vec input_vec, output_vec;

  input_vec.push_back(input_buffer);
  output_vec.push_back(output_buffer);

  xhcl::mem_map mem_map1 = {{MEM_IN, input_vec}, {MEM_OUT, output_vec}};
  xhcl::mem_map mem_map2 = {{MEM_IN, output_vec}, {MEM_OUT, output_vec}};

  float alpha = 1.0f;
  float beta = 0.0f;


  xhcl::ops::activation::desc relu_desc(
      handle, xhcl::op_t::relu, input_desc, output_desc,
      &alpha, &beta);

  xhcl::ops::activation::desc gelu_desc(
      handle, xhcl::op_t::gelu, input_desc, output_desc);

  xhcl::ops::activation relu_forward(relu_desc);
  xhcl::ops::activation gelu_forward(gelu_desc);

  xhcl::param_map param_map1 = {{ALPHA, &alpha}, {BETA, &beta}};
  queue.add_op(relu_forward, mem_map1, param_map1);
  queue.add_op(gelu_forward, mem_map2, param_map1);

  xhcl::memcpy_h2d(vec_src.data(), input_buffer);
  queue.run();
  xhcl::memcpy_d2h(output_buffer, vec_dst.data());

  for (int i = 0; i < vec_dst.size(); i++) {
    std::cout << "after relu_sycl, output[" << i << "] = " << vec_dst[i]
              << std::endl;
  }

  input_buffer.free();
  output_buffer.free();

  return 0;
}

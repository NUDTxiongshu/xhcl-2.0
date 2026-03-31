#include <iostream>

#include "xhcl/xhcl.hpp"

int main() {
  xhcl::handle handle;
  xhcl::stream_id stream0 = handle.createStream();

  std::vector<float> vec1{1.0, -1.0, 2.0, -2.0, 3.0};
  std::vector<float> vec2{1.0, -1.0, 2.0, -2.0, 3.0};
  // Create src and dst memory descriptors.
  auto vec1_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                         xhcl::format_tag::NCHW);
  auto vec2_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                         xhcl::format_tag::NCHW);

  // Create src memory objects.
  auto vec1_mem = xhcl::buffer(handle, vec1.data(), vec1_desc);
  auto vec2_mem = xhcl::buffer(handle, vec2.data(), vec2_desc);
  auto vec3_mem = xhcl::buffer(handle, vec2.data(), vec2_desc);

  std::cout << vec1_mem.getSyclBuffer() << std::endl;
  std::cout << vec2_mem.getSyclBuffer() << std::endl;
  std::cout << vec3_mem.getSyclBuffer() << std::endl;
}

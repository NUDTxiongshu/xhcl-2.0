#include <iostream>
#include <vector>

#include "xhcl/xhcl.hpp"
int main(int argc, char **argv) {
  xhcl::handle handle0;
  xhcl::handle handle1;
  xhcl::stream_id stream0 = handle.createStream();
  xhcl::stream_id stream1 = handle.createStream();

  std::vector<float> vec_src0{1.0, -1.0, 2.0, -2.0, 3.0};
  std::vector<float> vec_dst0(1 * 5, 0.0f);

  std::vector<float> vec_src1{1.0, -1.0, 3.0, -2.0, 5.0};
  std::vector<float> vec_dst1(1 * 5, 0.0f);
  auto src_0_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
  auto dst_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                        xhcl::format_tag::DEFAULT);

  auto src_0_mem0 = xhcl::buffer(handle0, vec_src0.data(), src_0_desc);
  auto dst_mem0 = xhcl::buffer(handle0, vec_dst0.data(), dst_desc);

  auto src_0_mem1 = xhcl::buffer(handle1, vec_src1.data(), src_0_desc);
  auto dst_mem1 = xhcl::buffer(handle1, vec_dst1.data(), dst_desc);

  xhcl::ops::activation relu_forward0(
      handle0, xhcl::activation_t::relu_forward, src_0_desc, dst_desc);

  xhcl::ops::activation relu_forward1(
      handle1, xhcl::activation_t::relu_forward, src_0_desc, dst_desc);

  relu_forward0.run(handle0.getStream(), src_0_mem0, dst_mem0);
  relu_forward1.run(handle1.getStream(stream1), src_0_mem1, dst_mem1);

  handle0.sync();
  handle1.sync();

  dst_mem0.dataTransfer(handle0, vec_dst0.data(), xhcl::trans_direct::D2H);
  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "after vec_dst0[" << i << "] = " << vec_dst0[i] << std::endl;
  }
  dst_mem1.dataTransfer(handle1, vec_dst1.data(), xhcl::trans_direct::D2H);
  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "after vec_dst1[" << i << "] = " << vec_dst1[i] << std::endl;
  }

  src_0_mem0.free();
  dst_mem0.free();
  src_0_mem1.free();
  dst_mem1.free();

  handle0.destroy();
  handle1.destroy();
}

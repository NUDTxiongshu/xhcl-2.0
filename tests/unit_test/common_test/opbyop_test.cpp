#include "ops_test.hpp"
#include "xhcl/xhcl.hpp"
namespace ops_test {
void opbyop_test(std::vector<float>& input0, std::vector<float>& input1,
                 std::vector<float>& output0, std::vector<float>& output1) {
  xhcl::handle handle;
  xhcl::stream_id stream0 = handle.createStream();

  // Create src and dst memory descriptors.
  auto common_desc = xhcl::buffer::desc({1, 5}, xhcl::type::FP32,
                                           xhcl::format_tag::DEFAULT);

  // Create src memory objects.
  auto input0_mem = xhcl::buffer(handle, input0.data(), common_desc);
  auto input1_mem = xhcl::buffer(handle, input1.data(), common_desc);
  auto output0_mem = xhcl::buffer(handle, output0.data(), common_desc);
  auto output1_mem = xhcl::buffer(handle, output1.data(), common_desc);

  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "before output0[" << i << "] = " << output0[i] << std::endl;
  }
  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "before output1[" << i << "] = " << output1[i] << std::endl;
  }

  xhcl::ops::activation relu_forward(
      handle, xhcl::activation_t::relu_forward, common_desc, common_desc);
  xhcl::ops::elementwise madd(handle, xhcl::elementwise_t::add,
                                 common_desc, common_desc, common_desc);

  relu_forward.run(handle.getStream(), input0_mem, output0_mem);
  madd.run(handle.getStream(), output0_mem, input1_mem, output1_mem);

  output0_mem.dataTransfer(handle, output0.data(), xhcl::trans_direct::D2H);
  output1_mem.dataTransfer(handle, output1.data(), xhcl::trans_direct::D2H);

  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "after output0[" << i << "] = " << output0[i] << std::endl;
  }
  for (int i = 0; i < 1 * 5; i++) {
    std::cout << "after output1[" << i << "] = " << output1[i] << std::endl;
  }

  input0_mem.free();
  input1_mem.free();
  output0_mem.free();
  output1_mem.free();

  handle.destroy();
}
}  // namespace ops_test

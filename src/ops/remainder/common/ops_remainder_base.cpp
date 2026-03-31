#ifndef _OPS_REMAINDER_IMPL_CPP_
#define _OPS_REMAINDER_IMPL_CPP_

#ifdef NVIDIA
#include "cuda_remainder_impl.hpp"
#endif
#include "sycl_remainder_impl.hpp"

#define REMAINDER_GROUP_SIZE 256

namespace xhcl {
namespace ops {

remainder::remainder(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor,
                     xhcl::tensor &output_tensor)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _input0_tensor(input0_tensor),
      _input1_tensor(input1_tensor),
      _output_tensor(output_tensor) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<remainder_factor>::create("remainder");
      break;
    default:
      throw unimplemented("xhcl", "remainder", ": unsupport runway!");
      break;
  }
}

void remainder::run() {
  _func_impl.value()->impl(_handle, _input0_tensor, _input1_tensor,
                           _output_tensor);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_REMAINDER_IMPL_CPP_

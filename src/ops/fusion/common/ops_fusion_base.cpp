#ifndef _OPS_FUSION_BASE_CPP_
#define _OPS_FUSION_BASE_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_fusion_impl.hpp"
#endif
#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {

fusion::fusion(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
               xhcl::tensor &input1, xhcl::tensor &input2, xhcl::tensor &output,
               void *alpha, void *beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input0(input0),
      _input1(input1),
      _input2(input2),
      _output(output),
      _alpha(alpha),
      _beta(beta),
      _runway(runway) {
  switch (this->getRunWay()) {
    case xhcl::op_t::addcdiv:
      _func_impl = factor<fusion_factor>::create("addcdiv");
      break;
    case xhcl::op_t::addcmul:
      _func_impl = factor<fusion_factor>::create("addcmul");
      break;
    case xhcl::op_t::addmm:
      _func_impl = factor<fusion_factor>::create("addmm");
      break;
    default:
      printf("not support now!\n");
      break;
  }
}

fusion::fusion(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input0,
               xhcl::tensor &input1, xhcl::tensor &output)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input0(input0),
      _input1(input1),
      _input2(input1),
      _output(output),
      _runway(runway) {
  switch (this->getRunWay()) {
    case xhcl::op_t::bmm:
      _func_impl = factor<fusion_factor>::create("bmm");
      break;
    default:
      printf("not support now!\n");
      break;
  }
}

void fusion::run() {
  _func_impl.value()->impl(_handle, _input0, _input1, _input2, _output, _alpha,
                           _beta);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_MEAN_BASE_CPP_

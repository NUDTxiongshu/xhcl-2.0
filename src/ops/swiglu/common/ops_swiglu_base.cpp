#ifndef __OPS_SWIGLU_BASE_CPP__
#define __OPS_SWIGLU_BASE_CPP__

#include "sycl_swiglu_impl.hpp"

namespace xhcl {
namespace ops {

swiglu::swiglu(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                xhcl::tensor &weight, xhcl::tensor &bias, xhcl::tensor &output,
                float beta)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _weight(weight),
      _bias(bias),
      _output(output),
      _beta(beta) {
  switch (runway) {
    case xhcl::op_t::swiglu:
      _func_impl = factor<swiglu_factor>::create("swiglu");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void swiglu::run() {
  _func_impl.value()->impl(_handle, _input, _weight, _bias, _output, _beta);
}

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_SWIGLU_BASE_CPP__

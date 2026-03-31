#ifndef __OPS_LINEAR_BASE_CPP__
#define __OPS_LINEAR_BASE_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_linear_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_linear_impl.hpp"
#endif

#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {

linear::linear(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
               xhcl::tensor &output, xhcl::tensor &weight, xhcl::tensor &bias,
               bool aten_linear_option)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _output(output),
      _weight(weight),
      _bias(bias),
      _aten_linear_option(aten_linear_option),
      _runway(runway) {
  if (this->getRunWay() == xhcl::op_t::forward) {
    DEBUG("--- linear_forward INIT()\n");
    _func_impl = factor<linear_factor>::create("linear");
  } else {
    throw unimplemented("xhcl", "linear", "linear not support method!");
  }
}

void linear::run() {
  _func_impl.value()->impl(_handle, _input, _output, _weight, _bias,
                           _aten_linear_option);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_LINEAR_IMPL_CPP__

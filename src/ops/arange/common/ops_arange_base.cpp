#ifndef _OPS_ARANGE_FACTOR_CPP_
#define _OPS_ARANGE_FACTOR_CPP_


#include "sycl_arange_impl.hpp"

namespace xhcl {
namespace ops {

arange::arange(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &output,
               void *start, void *end, void *step)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _runway(runway),
      _output(output),
      _start(start),
      _end(end),
      _step(step) {
  switch (runway) {
    case xhcl::op_t::forward:
      _func_impl = factor<arange_factor>::create("arange");
      break;
    default:
      throw unimplemented("xhcl", "arange", ": unsupport runway!");
      break;
  }
}

void arange::run() {
  _func_impl.value()->impl(_handle, _output, _start, _end, _step);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_ARANGE_FACTOR_CPP_

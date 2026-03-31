#ifndef __OPS_HISTGRAM_BASE_CPP__
#define __OPS_HISTGRAM_BASE_CPP__

#include "sycl_histgram_impl.hpp"

namespace xhcl {
namespace ops {

histgram::histgram(xhcl::handle &handle, xhcl::op_t runway, xhcl::tensor &input,
                    xhcl::tensor &output, int num_levels,
                    float lower_level, float upper_level)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input(input),
      _output(output),
      _num_levels(num_levels),
      _lower_level(lower_level),
      _upper_level(upper_level) {
  switch (runway) {
    case xhcl::op_t::histgram:
      _func_impl = factor<histgram_factor>::create("histgram");
      break;
    default:
      printf("unsupport type!\n");
  }
}

void histgram::run() {
  _func_impl.value()->impl(_handle, _input, _output, _num_levels, _lower_level,
                           _upper_level);
}

}  // namespace ops

}  // namespace xhcl

#endif  // __OPS_HISTGRAM_BASE_CPP__

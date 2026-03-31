#ifndef _OPS_IAMAX_BASE_CPP_
#define _OPS_IAMAX_BASE_CPP_

#ifdef NVIDIA_PLATFORM
#include "cuda_iamax_impl.hpp"
#endif

#ifdef AMD_PLATFORM
#include "rocm_iamax_impl.hpp"
#endif

#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {

iamax::iamax(xhcl::handle &handle, xhcl::op_t runway,
             xhcl::tensor &input_tensor, xhcl::tensor &output_tensor, int incx)
    : _desc(op_base::desc(handle)),
      xhcl::op_base(_desc),
      _handle(handle),
      _input_tensor(input_tensor),
      _output_tensor(output_tensor),
      _runway(runway),
      _incx(incx) {
  _func_impl = factor<iamax_factor>::create("iamax");
  switch (this->getRunWay()) {
    case xhcl::op_t::forward:
      DEBUG(" ----- mean_alldims_row INIT() \n");
      handle.init_temp_mem(2 * 128, xhcl::type::FP32);
      _temp_mem_device = handle.get_temp_mem();
      break;
    default:
      throw unimplemented("xhcl", "iamax", "iamax not support method!");
      break;
  }
}

void iamax::run() {
  _func_impl.value()->impl(_handle, _input_tensor, _output_tensor,
                           this->_temp_mem_device);
}

}  // namespace ops
}  // namespace xhcl

#endif  // _OPS_IAMAX_BASE_CPP_

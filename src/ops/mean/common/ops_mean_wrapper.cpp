#ifndef __OPS_MEAN_WRAPPER_CPP__
#define __OPS_MEAN_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_mean_impl.hpp"
#endif
#include "sycl_mean_impl.hpp"

namespace xhcl {
namespace ops {
#ifdef ORIGIN_TEST
// Important!!!
// used for impl choice;
xhcl::ops::sycl_mean_tensor sycl_mean_impl;
xhcl::ops::cuda_mean_tensorcuda_mean_impl;

void mean_forward(xhcl::handle &handle, xhcl::op_t mean_type,
                  xhcl::tensor &input, xhcl::tensor &output,
                  int dimension) {
  // used for platform select
  auto device = handle.getDevice().getDeviceType();
  xhcl::ops::mean_impl *mean_impl = &cuda_mean_impl;
  if (device != xhcl::device_type::NVIDIA) {
    mean_impl = &sycl_mean_impl;
  }
  switch (mean_type) {
    case xhcl::op_t::single_dim_row:
      DEBUG(" ----- mean_alldims_row INIT() \n");
      mean_impl->mean_singledim_row_forward(handle, input, output, dimension);
      break;
    case xhcl::op_t::single_dim_col:
      DEBUG(" ----- mean_alldims_col INIT() \n");
      mean_impl->mean_singledim_col_forward(handle, input, output, dimension);
      break;
    case xhcl::op_t::all_dims_row:
      DEBUG(" ----- mean_alldims_row INIT() \n");
      mean_impl->mean_alldims_row_forward(handle, input, output);
      break;
    case xhcl::op_t::all_dims_col:
      DEBUG(" ----- mean_alldims_col INIT() \n");
      mean_impl->mean_alldims_col_forward(handle, input, output);
      break;
    default:
      throw unimplemented("xhcl", "mean", "mean not support method!");
      break;
  }
  return;
}
#endif
}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_MEAN_WRAPPER_CPP__

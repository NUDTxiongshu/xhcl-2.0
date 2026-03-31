#ifndef __SYCL_AXPY_IMPL_CPP__
#define __SYCL_AXPY_IMPL_CPP__

#include "sycl_axpy_impl.hpp"

namespace xhcl {
namespace ops {

void axpy_sycl::impl(xhcl::handle &handle, int n, void *alpha, xhcl::tensor &x,
                     int incx, xhcl::tensor &y, int incy) {
  DEBUG("axpy sycl fator enter\n");
  auto data_type = x.t_desc->type;
  int x_size = x.t_desc->size;
  auto x_ts_data = static_cast<tensor_data *>(x.ts_data);
  auto y_ts_data = static_cast<tensor_data *>(y.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha_f = static_cast<float *>(alpha);
    auto x_buffer = sycl_buffer_reinterpret<float>(handle, x_ts_data);
    auto y_buffer = sycl_buffer_reinterpret<float>(handle, y_ts_data);
    axpy_base::axpy_forward_fp32(sycl_queue, x_size, alpha_f, &x_buffer, incx,
                                 &y_buffer, incy);
  } else {
    throw type_error("xhcl", "axpy", ": data type error!");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_AXPY_IMPL_CPP__

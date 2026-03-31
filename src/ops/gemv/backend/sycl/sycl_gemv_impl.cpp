#ifndef __OPS_GEMV_IMPL_CPP__
#define __OPS_GEMV_IMPL_CPP__

#include "sycl_gemv_impl.hpp"

namespace xhcl {
namespace ops {

void xhcl::ops::gemv_sycl::impl(xhcl::handle &handle, xhcl::tensor &x_tensor,
                                xhcl::tensor &A_tensor,
                                xhcl::tensor &y_tensor) {
  DEBUG("ENTER\n");
  DEBUG("sycl gemv use tensor!\n");
  auto data_type = A_tensor.t_desc->type;
  auto M = x_tensor.t_desc->size;
  auto N = y_tensor.t_desc->size;

  auto x_tmp = static_cast<tensor_data *>(x_tensor.ts_data);
  auto A_tmp = static_cast<tensor_data *>(A_tensor.ts_data);
  auto y_tmp = static_cast<tensor_data *>(y_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto x_data = sycl_buffer_reinterpret<float>(handle, x_tmp);
    auto A_data = sycl_buffer_reinterpret<float>(handle, A_tmp);
    auto y_data = sycl_buffer_reinterpret<float>(handle, y_tmp);
    gemv_base::gemv_fp32(handle, &x_data, &A_data, &y_data, M, N);
  } else if (data_type == xhcl::type::FP16) {
    auto x_data = sycl_buffer_reinterpret<::sycl::half>(handle, x_tmp);
    auto A_data = sycl_buffer_reinterpret<::sycl::half>(handle, A_tmp);
    auto y_data = sycl_buffer_reinterpret<::sycl::half>(handle, y_tmp);
    gemv_base::gemv_fp16(handle, &x_data, &A_data, &y_data, M, N);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif

#ifndef __SYCL_SCAL_IMPL_CPP__
#define __SYCL_SCAL_IMPL_CPP__

#include "sycl_scal_impl.hpp"

namespace xhcl {
namespace ops {

void scal_sycl::impl(xhcl::handle &handle, int n, void *alpha,
                     xhcl::tensor &input, int incx) {
  DEBUG("scal sycl fator enter\n");
  auto data_type = input.t_desc->type;
  int input_size = input.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(input.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *alpha_f = static_cast<float *>(alpha);
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    scal_base::scal_forward_fp32(sycl_queue, input_size, alpha_f, &input_buffer,
                                 incx);
  } else {
    throw type_error("xhcl", "scal", ": data type error!");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SCAL_IMPL_CPP__

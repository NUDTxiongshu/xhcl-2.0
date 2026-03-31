#ifndef __SYCL_ARANGE_IMPL_CPP__
#define __SYCL_ARANGE_IMPL_CPP__

#include "sycl_arange_impl.hpp"

namespace xhcl {
namespace ops {

void arange_sycl::impl(xhcl::handle &handle, xhcl::tensor &output, void *start,
                       void *end, void *step) {
  DEBUG("arange sycl fator enter\n");
  auto data_type = output.t_desc->type;
  int output_size = output.t_desc->size;
  auto output_ts_data = static_cast<tensor_data *>(output.ts_data);

  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    float *start_v = static_cast<float *>(start);
    float *end_v = static_cast<float *>(end);
    float *step_v = static_cast<float *>(step);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    arange_base::arange_forward_fp32(sycl_queue, &output_buffer, *start_v,
                                     *end_v, *step_v);
  } else {
    throw type_error("xhcl", "arange", ": data type error!");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ARANGE_IMPL_CPP__

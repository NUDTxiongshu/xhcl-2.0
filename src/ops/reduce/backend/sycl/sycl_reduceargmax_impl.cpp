#ifndef __SYCL_REDUCEARGMAX_IMPL_CPP__
#define __SYCL_REDUCEARGMAX_IMPL_CPP__

#include "sycl_reduce_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_mean_buffer-------------------------------
void xhcl::ops::reduce_argmax_sycl::impl(xhcl::handle &handle,
                                      xhcl::tensor &input_tensor,
                                      xhcl::tensor &output_tensor,
                                      void *op_params) {
  DEBUG("ENTER\n");
  DEBUG("sycl reduceargmax use tensor!\n");
  auto data_type = input_tensor.t_desc->type;
  int data_size = input_tensor.t_desc->size;

  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    reduce_base::reduceargmax_fp32(handle, &i_data, &o_data, data_size);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    reduce_base::reduceargmax_fp16(handle, &i_data, &o_data, data_size);
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    auto i_data = sycl_buffer_reinterpret<int8_t>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    reduce_base::reduceargmax_int8(handle, &i_data, &o_data, data_size);
#endif
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REDUCEARGMAX_IMPL_CPP__

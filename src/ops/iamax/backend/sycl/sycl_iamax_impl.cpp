#ifndef __SYCL_IAMAX_IMPL_CPP__
#define __SYCL_IAMAX_IMPL_CPP__

#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_mean_buffer-------------------------------
void xhcl::ops::iamax_sycl::impl(xhcl::handle &handle,
                                 xhcl::tensor &input_tensor,
                                 xhcl::tensor &output_tensor,
                                 void *temp_mem_device) {
  DEBUG("ENTER\n");
  DEBUG("sycl iamax use tensor!\n");
  auto data_type = input_tensor.t_desc->type;
  int data_size = input_tensor.t_desc->size;

  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    iamax_base::iamax_fp32(handle, &i_data, &o_data, data_size,
                           temp_mem_device);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    iamax_base::iamax_fp16(handle, &i_data, &o_data, data_size,
                           temp_mem_device);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MEAN_IMPL_CPP__

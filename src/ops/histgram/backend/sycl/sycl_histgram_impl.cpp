#ifndef __SYCL_HISTGRAM_IMPL_CPP__
#define __SYCL_HISTGRAM_IMPL_CPP__

#include "sycl_histgram_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_mean_buffer-------------------------------
void xhcl::ops::histgram_sycl::impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                                    xhcl::tensor &output_tensor, int num_levels,
                                    float lower_level, float upper_level) {
  DEBUG("ENTER\n");
  DEBUG("sycl histgram use tensor!\n");
  auto data_type = input_tensor.t_desc->type;
  int data_size = input_tensor.t_desc->size;

  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    histgram_base::histgram_fp32(handle, &i_data, &o_data, num_levels,
                                    lower_level, upper_level, data_size);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<int>(handle, o_tmp);
    histgram_base::histgram_fp16(handle, &i_data, &o_data, num_levels,
                                    lower_level, upper_level, data_size);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_HISTGRAM_IMPL_CPP__
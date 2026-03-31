#ifndef __SYCL_SWIGLU_IMPL_CPP__
#define __SYCL_SWIGLU_IMPL_CPP__

#include "sycl_swiglu_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_mean_buffer-------------------------------
void xhcl::ops::swiglu_sycl::impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                                    xhcl::tensor &weight_tensor, xhcl::tensor &bias_tensor,
                                    xhcl::tensor &output_tensor, float beta) {
  DEBUG("ENTER\n");
  DEBUG("sycl swiglu use tensor!\n");
  auto data_type = input_tensor.t_desc->type;
  int data_size = input_tensor.t_desc->size;
  auto l_dims = input_tensor.t_desc->dims;
  auto r_dims = weight_tensor.t_desc->dims;
  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3] / 2;
  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);
  auto weight_tmp = static_cast<tensor_data *>(weight_tensor.ts_data);
  auto bias_tmp = static_cast<tensor_data *>(bias_tensor.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    auto weight_data = sycl_buffer_reinterpret<float>(handle, weight_tmp);
    auto bias_data = sycl_buffer_reinterpret<float>(handle, bias_tmp);
    swiglu_base::swiglu_fp32(handle, &i_data, &weight_data, &bias_data, 
                                &o_data, beta, M, N, K);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    auto weight_data = sycl_buffer_reinterpret<::sycl::half>(handle, weight_tmp);
    auto bias_data = sycl_buffer_reinterpret<::sycl::half>(handle, bias_tmp);
    swiglu_base::swiglu_fp16(handle, &i_data, &weight_data, &bias_data, 
                                &o_data, beta, M, N, K);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SWIGLU_IMPL_CPP__
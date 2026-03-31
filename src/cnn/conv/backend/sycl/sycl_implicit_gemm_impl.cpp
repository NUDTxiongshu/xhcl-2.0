#ifndef __SYCL_IMPLICIT_GEMM_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_IMPL_CPP__

#include "sycl_conv_impl.hpp"

namespace xhcl {
namespace cnn {

void implicit_gemm_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                              xhcl::tensor &filter, xhcl::tensor &output,
                              xhcl::cnn::conv_params &params, void *alpha,
                              void *beta) {
  DEBUG("sycl direct_conv use tensor!\n");
  auto data_type = input.t_desc->type;

  auto i_tmp = static_cast<tensor_data *>(input.ts_data);
  auto f_tmp = static_cast<tensor_data *>(filter.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto i_data = sycl_buffer_reinterpret<float>(handle, i_tmp);
    auto f_data = sycl_buffer_reinterpret<float>(handle, f_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    cnn_base::implicit_gemm_fp32(handle, &i_data, &f_data, &o_data, params,
                                 alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = sycl_buffer_reinterpret<::sycl::half>(handle, i_tmp);
    auto f_data = sycl_buffer_reinterpret<::sycl::half>(handle, f_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    cnn_base::implicit_gemm_fp16(handle, &i_data, &f_data, &o_data, params,
                                 alpha, beta);
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    auto i_data = sycl_buffer_reinterpret<int8_t>(handle, i_tmp);
    auto f_data = sycl_buffer_reinterpret<int8_t>(handle, f_tmp);
    auto o_data = sycl_buffer_reinterpret<int8_t>(handle, o_tmp);
    cnn_base::implicit_gemm_int8(handle, &i_data, &f_data, &o_data, params,
                                 alpha, beta);
#endif
  } else if (data_type == xhcl::type::BF16) {
#ifdef BF16_SUP
    auto i_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, i_tmp);
    auto f_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, f_tmp);
    auto o_data = sycl_buffer_reinterpret<xhcl::bfloat16>(handle, o_tmp);
    cnn_base::implicit_gemm_bf16(handle, &i_data, &f_data, &o_data, params,
                                 alpha, beta);
#endif
  }
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_IMPLICIT_GEMM_IMPL_CPP__

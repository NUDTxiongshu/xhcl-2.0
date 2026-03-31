#ifndef __SYCL_BATCHNORMAL_inference_IMPL_CPP__
#define __SYCL_BATCHNORMAL_inference_IMPL_CPP__

#include "sycl_normalization_impl.hpp"

namespace xhcl {
namespace ops {

//----------- sycl_normalization_buffer-----------
void xhcl::ops::batchnormal_inference_sycl::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
    xhcl::tensor &running_var, void *tmp_device, float epsilon) {
  DEBUG("ENTER\n");
  DEBUG("sycl batchnormal use tensor!\n");
  auto data_type = input.t_desc->type;
  auto input_shape = input.t_desc->dims;
  auto format = input.t_desc->ftag;

  auto input_tmp = static_cast<tensor_data *>(input.ts_data);
  auto output_tmp = static_cast<tensor_data *>(output.ts_data);
  auto gamma_tmp = static_cast<tensor_data *>(gamma.ts_data);
  auto beta_tmp = static_cast<tensor_data *>(beta.ts_data);
  auto running_mean_tmp = static_cast<tensor_data *>(running_mean.ts_data);
  auto running_var_tmp = static_cast<tensor_data *>(running_var.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_data = sycl_buffer_reinterpret<float>(handle, input_tmp);
    auto output_data = sycl_buffer_reinterpret<float>(handle, output_tmp);
    auto gamma_data = sycl_buffer_reinterpret<float>(handle, gamma_tmp);
    auto beta_data = sycl_buffer_reinterpret<float>(handle, beta_tmp);
    auto running_mean_data =
        sycl_buffer_reinterpret<float>(handle, running_mean_tmp);
    auto running_var_data =
        sycl_buffer_reinterpret<float>(handle, running_var_tmp);
    normal_base::batchnormal_inference_fp32(
        handle, &input_data, &output_data, &gamma_data, &beta_data,
        &running_mean_data, &running_var_data, input_shape, format, epsilon);
  } else if (data_type == xhcl::type::FP16) {
    auto input_data = sycl_buffer_reinterpret<::sycl::half>(handle, input_tmp);
    auto output_data =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tmp);
    auto gamma_data = sycl_buffer_reinterpret<float>(handle, gamma_tmp);
    auto beta_data = sycl_buffer_reinterpret<float>(handle, beta_tmp);
    auto running_mean_data =
        sycl_buffer_reinterpret<float>(handle, running_mean_tmp);
    auto running_var_data =
        sycl_buffer_reinterpret<float>(handle, running_var_tmp);
    normal_base::batchnormal_inference_fp16(
        handle, &input_data, &output_data, &gamma_data, &beta_data,
        &running_mean_data, &running_var_data, input_shape, format, epsilon);
  } else if (data_type == xhcl::type::INT8) {
#ifdef INT8_SUP
    auto input_data = sycl_buffer_reinterpret<int8_t>(handle, input_tmp);
    auto output_data = sycl_buffer_reinterpret<int8_t>(handle, output_tmp);
    auto gamma_data = sycl_buffer_reinterpret<float>(handle, gamma_tmp);
    auto beta_data = sycl_buffer_reinterpret<float>(handle, beta_tmp);
    auto running_mean_data =
        sycl_buffer_reinterpret<float>(handle, running_mean_tmp);
    auto running_var_data =
        sycl_buffer_reinterpret<float>(handle, running_var_tmp);
    normal_base::batchnormal_inference_int8(
        handle, &input_data, &output_data, &gamma_data, &beta_data,
        &running_mean_data, &running_var_data, input_shape, format, epsilon);
#endif
  } else if (data_type == xhcl::type::BF16) {
#ifdef BF16_SUP
    auto input_data =
        sycl_buffer_reinterpret<xhcl::bfloat16>(handle, input_tmp);
    auto output_data =
        sycl_buffer_reinterpret<xhcl::bfloat16>(handle, output_tmp);
    auto gamma_data = sycl_buffer_reinterpret<float>(handle, gamma_tmp);
    auto beta_data = sycl_buffer_reinterpret<float>(handle, beta_tmp);
    auto running_mean_data =
        sycl_buffer_reinterpret<float>(handle, running_mean_tmp);
    auto running_var_data =
        sycl_buffer_reinterpret<float>(handle, running_var_tmp);
    normal_base::batchnormal_inference_bf16(
        handle, &input_data, &output_data, &gamma_data, &beta_data,
        &running_mean_data, &running_var_data, input_shape, format, epsilon);
#endif
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_BATCHNORMAL_IMPL_CPP__

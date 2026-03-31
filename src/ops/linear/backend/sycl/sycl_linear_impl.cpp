#ifndef __OPS_LINEAR_IMPL_CPP__
#define __OPS_LINEAR_IMPL_CPP__

#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {

void xhcl::ops::linear_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                                  xhcl::tensor &output, xhcl::tensor &weight,
                                  xhcl::tensor &bias, bool aten_linear_option) {
  DEBUG("ENTER\n");
  DEBUG("sycl linear use tensor!\n");
  auto data_type = input.t_desc->type;
  auto input_shape = input.t_desc->dims;
  auto output_shape = output.t_desc->dims;
  int64_t batch_size = 1;
  if (input_shape[0] != output_shape[0]) {
    throw size_error("xhcl", "linear_sycl", "input&output batch size error!");
  } else {
    batch_size = input_shape[0];
  }
  auto input_size = input_shape[1];
  auto output_size = output_shape[1];

  auto input_tmp = static_cast<tensor_data *>(input.ts_data);
  auto output_tmp = static_cast<tensor_data *>(output.ts_data);
  auto weight_tmp = static_cast<tensor_data *>(weight.ts_data);
  auto bias_tmp = static_cast<tensor_data *>(bias.ts_data);

  if (aten_linear_option) {
    if (data_type == xhcl::type::FP32) {
      auto input_data = sycl_buffer_reinterpret<float>(handle, input_tmp);
      auto output_data = sycl_buffer_reinterpret<float>(handle, output_tmp);
      auto weight_data = sycl_buffer_reinterpret<float>(handle, weight_tmp);
      auto bias_data = sycl_buffer_reinterpret<float>(handle, bias_tmp);
      linear_base::aten_linear_forward_fp32(
          handle, &input_data, &output_data, &weight_data, &bias_data,
          input_size, output_size, batch_size);
    } else if (data_type == xhcl::type::FP16) {
      auto input_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, input_tmp);
      auto output_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_tmp);
      auto weight_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, weight_tmp);
      auto bias_data = sycl_buffer_reinterpret<::sycl::half>(handle, bias_tmp);
      //   linear_base::aten_linear_forward_fp16(handle, input_data,
      //   output_data,
      //                                    weight_data, bias_data, input_size,
      //                                    output_size,batch_size);
    }
  } else {
    if (data_type == xhcl::type::FP32) {
      auto input_data = sycl_buffer_reinterpret<float>(handle, input_tmp);
      auto output_data = sycl_buffer_reinterpret<float>(handle, output_tmp);
      auto weight_data = sycl_buffer_reinterpret<float>(handle, weight_tmp);
      auto bias_data = sycl_buffer_reinterpret<float>(handle, bias_tmp);
      linear_base::linear_forward_fp32(handle, &input_data, &output_data,
                                       &weight_data, &bias_data, input_size,
                                       output_size);
    } else if (data_type == xhcl::type::FP16) {
      auto input_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, input_tmp);
      auto output_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, output_tmp);
      auto weight_data =
          sycl_buffer_reinterpret<::sycl::half>(handle, weight_tmp);
      auto bias_data = sycl_buffer_reinterpret<::sycl::half>(handle, bias_tmp);
      linear_base::linear_forward_fp16(handle, &input_data, &output_data,
                                       &weight_data, &bias_data, input_size,
                                       output_size);
    }
  }
}

}  // namespace ops
}  // namespace xhcl

#endif

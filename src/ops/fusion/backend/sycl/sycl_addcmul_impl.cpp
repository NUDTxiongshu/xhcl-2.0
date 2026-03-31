#ifndef __SYCL_ADDMUL_IMPL_CPP__
#define __SYCL_ADDMUL_IMPL_CPP__

#include "sycl_fusion_impl.hpp"

namespace xhcl {
namespace ops {

//----------- sycl_normalization_buffer-----------
void xhcl::ops::addcmul_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0,
                                   xhcl::tensor &input1, xhcl::tensor &input2,
                                   xhcl::tensor &output, void *value,
                                   void *invalid_parameter) {
  DEBUG("ENTER\n");
  DEBUG("sycl fusion_addcmul use tensor!\n");
  auto data_type = input0.t_desc->type;
  auto input_shape = input0.t_desc->dims;
  auto input_size = input0.t_desc->size;

  auto input0_tmp = static_cast<tensor_data *>(input0.ts_data);
  auto input1_tmp = static_cast<tensor_data *>(input1.ts_data);
  auto input2_tmp = static_cast<tensor_data *>(input2.ts_data);
  auto output_tmp = static_cast<tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input0_data = sycl_buffer_reinterpret<float>(handle, input0_tmp);
    auto input1_data = sycl_buffer_reinterpret<float>(handle, input1_tmp);
    auto input2_data = sycl_buffer_reinterpret<float>(handle, input2_tmp);
    auto output_data = sycl_buffer_reinterpret<float>(handle, output_tmp);

    fusion_base::addcmul_forward_fp32(handle, &input0_data, &input1_data,
                                      &input2_data, &output_data, value,
                                      input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input0_data =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_tmp);
    auto input1_data =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_tmp);
    auto input2_data =
        sycl_buffer_reinterpret<::sycl::half>(handle, input2_tmp);
    auto output_data =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tmp);
    fusion_base::addcmul_forward_fp16(handle, &input0_data, &input1_data,
                                      &input2_data, &output_data, value,
                                      input_size);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ADDMUL_IMPL_CPP__

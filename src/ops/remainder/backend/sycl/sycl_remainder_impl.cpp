#ifndef __SYCL_REMAINDER_IMPL_CPP__
#define __SYCL_REMAINDER_IMPL_CPP__

#include "sycl_remainder_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- sycl_remainder_tensor-------------------------------
void remainder_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                          xhcl::tensor &input1_tensor,
                          xhcl::tensor &output_tensor) {
  DEBUG("sycl remainder impl use tensor!\n");
  auto data_type_in0 = input0_tensor.t_desc->type;
  auto data_type_in1 = input1_tensor.t_desc->type;

  xhcl::ops::remainder_params remainder_params;
  remainder_params.input0_ts_shape = input0_tensor.t_desc->dims;
  remainder_params.input1_ts_shape = input1_tensor.t_desc->dims;
  remainder_params.input0_size = input0_tensor.t_desc->size;
  remainder_params.input1_size = input1_tensor.t_desc->size;
  for (int i = 0; i < remainder_params.input0_ts_shape.size(); i++) {
    if (remainder_params.input0_ts_shape[i] !=
        remainder_params.input1_ts_shape[i]) {
      if (remainder_params.input1_ts_shape[i] == 1) {
        if (i == 0) {
          remainder_params.dim0_tag = 0;
        } else if (i == 1) {
          remainder_params.dim1_tag = 0;
        } else if (i == 2) {
          remainder_params.dim2_tag = 0;
        } else if (i == 3) {
          remainder_params.dim3_tag = 0;
        }
      } else {
        throw size_error("xhcl", "remainder", "input size error!");
      }
    }
  }

  auto input0_ts_data = static_cast<tensor_data *>(input0_tensor.ts_data);
  auto input1_ts_data = static_cast<tensor_data *>(input1_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(output_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type_in0 == xhcl::type::FP32 && data_type_in1 == xhcl::type::FP32) {
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    remainder_base::remainder_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::FP32 &&
             data_type_in1 == xhcl::type::FP16) {
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    remainder_base::remainder_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::FP32 &&
             data_type_in1 == xhcl::type::INT32) {
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    remainder_base::remainder_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::FP16 &&
             data_type_in1 == xhcl::type::FP32) {
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    remainder_base::remainder_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::INT32 &&
             data_type_in1 == xhcl::type::FP32) {
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    remainder_base::remainder_forward_fp32(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::FP16 &&
             data_type_in1 == xhcl::type::FP16) {
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    remainder_base::remainder_forward_fp16(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::FP16 &&
             data_type_in1 == xhcl::type::INT32) {
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    remainder_base::remainder_forward_fp16(sycl_queue, &input0_buffer,
                                           &input1_buffer, &output_buffer,
                                           remainder_params);
  } else if (data_type_in0 == xhcl::type::INT32 &&
             data_type_in1 == xhcl::type::FP16) {
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    throw type_error("xhcl", __func__,
                     "input0(int) input1(fp16) tnot support now");
  } else if (data_type_in0 == xhcl::type::INT32 &&
             data_type_in1 == xhcl::type::INT32) {
    auto input0_buffer = sycl_buffer_reinterpret<int>(handle, input0_ts_data);
    auto input1_buffer = sycl_buffer_reinterpret<int>(handle, input1_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<int>(handle, output_ts_data);
    throw type_error("xhcl", __func__,
                     "input0(int) input1(int) tnot support now");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_REMAINDER_IMPL_CPP__

#ifndef __SYCL_OPS_IMPL_CPP__
#define __SYCL_OPS_IMPL_CPP__

#include "sycl_others_impl.hpp"

namespace xhcl {
namespace ops {

void clamp_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                      xhcl::tensor &output, void *lower_limit,
                      void *upper_limit) {
  DEBUG("ENTER\n");
  auto data_type = input.t_desc->type;
  auto size = input.t_desc->size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  auto input_data = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_data = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_data);
    others_base::clamp_forward_fp32(sycl_queue, &input_buffer, &output_buffer,
                                    size, lower_limit, upper_limit);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_data);
    others_base::clamp_forward_fp16(sycl_queue, &input_buffer, &output_buffer,
                                    size, lower_limit, upper_limit);
  }
}

void dropout_sycl::impl(xhcl::handle &handle, xhcl::tensor &input,
                        xhcl::tensor &output, xhcl::tensor &tag, float p,
                        void *op_params) {
  DEBUG("sycl dropout forward impl enter!\n");
  auto data_type = input.t_desc->type;
  auto input_size = input.t_desc->size;
  auto input_ts_data = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_ts_data = static_cast<xhcl::tensor_data *>(output.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  auto tag_ts_data = static_cast<xhcl::tensor_data *>(tag.ts_data);
  auto tag_buffer = static_cast<::sycl::buffer<bool> *>(
      tag_ts_data->getTensorPtr(handle, SYCL_BACKEND));

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    others_base::dropout_forward_fp32(sycl_queue, &input_buffer, &output_buffer,
                                      tag_buffer, input_size, p);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    others_base::dropout_forward_fp16(sycl_queue, &input_buffer, &output_buffer,
                                      tag_buffer, input_size, p);
  } else {
    throw type_error("xhcl", "dropout", ": data type error!");
  }
}

void rsub_sycl::impl(xhcl::handle &handle, xhcl::tensor &input0,
                     xhcl::tensor &input1, xhcl::tensor &output, void *alpha) {
  DEBUG("ENTER\n");
  auto data_type = input0.t_desc->type;
  auto size = input0.t_desc->size;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto input0_data = static_cast<xhcl::tensor_data *>(input0.ts_data);
  auto input1_data = static_cast<xhcl::tensor_data *>(input1.ts_data);
  auto output_data = static_cast<xhcl::tensor_data *>(output.ts_data);

  if (data_type == xhcl::type::FP32) {
    auto input0_buffer = sycl_buffer_reinterpret<float>(handle, input0_data);
    auto input1_buffer = sycl_buffer_reinterpret<float>(handle, input1_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_data);
    others_base::rsub_forward_fp32(sycl_queue, &input0_buffer, &input1_buffer,
                                   &output_buffer, size, alpha);
  } else if (data_type == xhcl::type::FP16) {
    auto input0_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input0_data);
    auto input1_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input1_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_data);
    others_base::rsub_forward_fp16(sycl_queue, &input0_buffer, &input1_buffer,
                                   &output_buffer, size, alpha);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_IMPL_CPP__

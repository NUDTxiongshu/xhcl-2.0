#ifndef __SYCL_ACTIVATION_FACTOR_IMPL_CPP__
#define __SYCL_ACTIVATION_FACTOR_IMPL_CPP__
#include "sycl_activation_impl.hpp"

namespace xhcl {
namespace ops {

void relu_sycl::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("sycl relu factor impl use tensor!\n");

  auto data_type = src_tensor.t_desc->type;
  auto input_size = src_tensor.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(src_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(dst_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    activation_base::relu_forward_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    activation_base::relu_forward_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else {
    throw type_error("xhcl", "relu", ": data type error!");
  }
}

void gelu_sycl::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("sycl gelu impl use tensor!\n");

  auto data_type = src_tensor.t_desc->type;
  auto input_size = src_tensor.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(src_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(dst_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    activation_base::gelu_forward_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    activation_base::gelu_forward_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else {
    throw type_error("xhcl", "gelu", ": data type error!");
  }
}

void sigmoid_sycl::impl(xhcl::handle &handle, xhcl::op_t runway,
                        xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                        void *alpha, void *beta) {
  DEBUG("sycl sigmoid impl use tensor!\n");

  auto data_type = src_tensor.t_desc->type;
  auto input_size = src_tensor.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(src_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(dst_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    activation_base::sigmoid_forward_fp32(
        sycl_queue, &input_buffer, &output_buffer, alpha, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    activation_base::sigmoid_forward_fp16(
        sycl_queue, &input_buffer, &output_buffer, alpha, beta, input_size);
  } else {
    throw type_error("xhcl", "sigmoid", ": data type error!");
  }
}

void silu_sycl::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("sycl silu impl use tensor!\n");

  auto data_type = src_tensor.t_desc->type;
  auto input_size = src_tensor.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(src_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(dst_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    activation_base::silu_forward_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    activation_base::silu_forward_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else {
    throw type_error("xhcl", "silu", ": data type error!");
  }
}

void tanh_sycl::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("sycl tanh impl use tensor!\n");

  auto data_type = src_tensor.t_desc->type;
  auto input_size = src_tensor.t_desc->size;
  auto input_ts_data = static_cast<tensor_data *>(src_tensor.ts_data);
  auto output_ts_data = static_cast<tensor_data *>(dst_tensor.ts_data);
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_ts_data);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_ts_data);
    activation_base::tanh_forward_fp32(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_ts_data);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_ts_data);
    activation_base::tanh_forward_fp16(sycl_queue, &input_buffer,
                                       &output_buffer, alpha, beta, input_size);
  } else {
    throw type_error("xhcl", "tanh", ": data type error!");
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ACTIVATION_FACTOR_IMPL_CPP__

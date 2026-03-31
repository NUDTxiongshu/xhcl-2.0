#ifndef __SYCL_SOFTMAX_IMPL_CPP__
#define __SYCL_SOFTMAX_IMPL_CPP__

#include "sycl_softmax_impl.hpp"

namespace xhcl {
namespace ops {

#ifdef PERF_BUFFER
void xhcl::ops::sycl_softmax_buffer::fast_softmax_forward(
    const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
    xhcl::buffer &input, xhcl::buffer &output,
    xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta) {
  DEBUG("sycl fast softmax impl use buffer!\n");
  auto data_type = input.getBufferDesc().getType();
  auto format = input.getBufferDesc().getFormat();
  ::sycl::queue *queue =
      static_cast<::sycl::queue *>((stream.getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    softmax_base::fast_softmax_forward_fp32(queue, mode, format, input, output,
                                            softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    softmax_base::fast_softmax_forward_fp16(queue, mode, format, input, output,
                                            softmax_params, alpha, beta);
  }
}

void xhcl::ops::sycl_softmax_buffer::accurate_softmax_forward(
    const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
    xhcl::buffer &input, xhcl::buffer &output,
    xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta) {
  DEBUG("sycl accurate softmax impl use buffer!\n");
  auto data_type = input.getBufferDesc().getType();
  auto format = input.getBufferDesc().getFormat();
  ::sycl::queue *queue =
      static_cast<::sycl::queue *>((stream.getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    softmax_base::accurate_softmax_forward_fp32(
        queue, mode, format, input, output, softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    softmax_base::accurate_softmax_forward_fp16(
        queue, mode, format, input, output, softmax_params, alpha, beta);
  }
}

void xhcl::ops::sycl_softmax_buffer::log_softmax_forward(
    const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
    xhcl::buffer &input, xhcl::buffer &output,
    xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta) {
  DEBUG("sycl log softmax impl use buffer!\n");
  auto data_type = input.getBufferDesc().getType();
  auto format = input.getBufferDesc().getFormat();
  ::sycl::queue *queue =
      static_cast<::sycl::queue *>((stream.getSyclQueue())[0]);

  if (data_type == xhcl::type::FP32) {
    softmax_base::log_softmax_forward_fp32(queue, mode, format, input, output,
                                           softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    softmax_base::log_softmax_forward_fp16(queue, mode, format, input, output,
                                           softmax_params, alpha, beta);
  }
}
#endif

void softmax_fast_sycl::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                             xhcl::tensor &input, xhcl::tensor &output,
                             void *op_params, void *alpha, void *beta) {
  DEBUG("sycl fast softmax impl use tensor!\n");
  auto data_type = input.t_desc->type;
  auto format = input.t_desc->ftag;
  auto softmax_params = static_cast<xhcl::ops::softmax_params *>(op_params);
  ::sycl::queue *sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    softmax_base::fast_softmax_forward_fp32(sycl_queue, mode, format,
                                            &input_buffer, &output_buffer,
                                            softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    softmax_base::fast_softmax_forward_fp16(sycl_queue, mode, format,
                                            &input_buffer, &output_buffer,
                                            softmax_params, alpha, beta);
  }
}

void softmax_accurate_sycl::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                                 xhcl::tensor &input, xhcl::tensor &output,
                                 void *op_params, void *alpha, void *beta) {
  DEBUG("sycl accurate softmax impl use tensor!\n");
  auto data_type = input.t_desc->type;
  auto format = input.t_desc->ftag;
  auto softmax_params = static_cast<xhcl::ops::softmax_params *>(op_params);
  ::sycl::queue *sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    softmax_base::accurate_softmax_forward_fp32(sycl_queue, mode, format,
                                                &input_buffer, &output_buffer,
                                                softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    softmax_base::accurate_softmax_forward_fp16(sycl_queue, mode, format,
                                                &input_buffer, &output_buffer,
                                                softmax_params, alpha, beta);
  }
}

void softmax_log_sycl::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                            xhcl::tensor &input, xhcl::tensor &output,
                            void *op_params, void *alpha, void *beta) {
  DEBUG("sycl log softmax impl use tensor!\n");
  auto data_type = input.t_desc->type;
  auto format = input.t_desc->ftag;
  auto softmax_params = static_cast<xhcl::ops::softmax_params *>(op_params);
  ::sycl::queue *sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);
  auto input_tensor = static_cast<xhcl::tensor_data *>(input.ts_data);
  auto output_tensor = static_cast<xhcl::tensor_data *>(output.ts_data);
  if (data_type == xhcl::type::FP32) {
    auto input_buffer = sycl_buffer_reinterpret<float>(handle, input_tensor);
    auto output_buffer = sycl_buffer_reinterpret<float>(handle, output_tensor);
    softmax_base::log_softmax_forward_fp32(sycl_queue, mode, format,
                                           &input_buffer, &output_buffer,
                                           softmax_params, alpha, beta);
  } else if (data_type == xhcl::type::FP16) {
    auto input_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, input_tensor);
    auto output_buffer =
        sycl_buffer_reinterpret<::sycl::half>(handle, output_tensor);
    softmax_base::log_softmax_forward_fp16(sycl_queue, mode, format,
                                           &input_buffer, &output_buffer,
                                           softmax_params, alpha, beta);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SOFTMAX_IMPL_CPP__

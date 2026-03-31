#ifndef __SYCL_SOFTMAX_BUFFER_IMPL_CPP__
#define __SYCL_SOFTMAX_BUFFER_IMPL_CPP__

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
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_SOFTMAX_IMPL_CPP__

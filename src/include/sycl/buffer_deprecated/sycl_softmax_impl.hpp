#ifndef __SYCL_SOFTMAX_BUFFER_IMPL_HPP__
#define __SYCL_SOFTMAX_BUFFER_IMPL_HPP__

#include "common_impl.hpp"
#include "ops.hpp"
#include "ops_impl.hpp"

#define MIN_LIMIT -1000000.0

namespace xhcl {
namespace ops {

struct softmax_params {
  int group_limit = 1;
  int group_size = 1;
  int adims[3] = {0};
  int thread_size = 1;
  int row_loop_times = 1;
  int group_loop_times = 1;
  int group_num = 1;
  int col_dims_pad = 1;
  int row_num = 1;
  void **tmp_device = nullptr;
};

void softmax_para_cal(xhcl::SoftmaxMode_t mode, xhcl::buffer &input,
                      xhcl::ops::softmax_params &softmax_params);
// SYCL is the base impl.

class sycl_softmax_buffer : public softmax_impl {
 public:
  virtual void fast_softmax_forward(
      const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
      xhcl::buffer &input, xhcl::buffer &output,
      xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta);

  virtual void accurate_softmax_forward(
      const xhcl::handle::stream &stream, xhcl::SoftmaxMode_t mode,
      xhcl::buffer &input, xhcl::buffer &output,
      xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta);

  virtual void log_softmax_forward(const xhcl::handle::stream &stream,
                                   xhcl::SoftmaxMode_t mode,
                                   xhcl::buffer &input,
                                   xhcl::buffer &output,
                                   xhcl::ops::softmax_params &softmax_params,
                                   void *alpha, void *beta);
};

namespace softmax_base {
void fast_softmax_forward_fp32(::sycl::queue *queue,
                               xhcl::SoftmaxMode_t mode,
                               xhcl::format_tag format,
                               xhcl::buffer &input, xhcl::buffer &output,
                               xhcl::ops::softmax_params &softmax_params,
                               void *alpha, void *beta);

void fast_softmax_forward_fp16(::sycl::queue *queue,
                               xhcl::SoftmaxMode_t mode,
                               xhcl::format_tag format,
                               xhcl::buffer &input, xhcl::buffer &output,
                               xhcl::ops::softmax_params &softmax_params,
                               void *alpha, void *beta);

void accurate_softmax_forward_fp32(
    ::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
    xhcl::format_tag format, xhcl::buffer &input, xhcl::buffer &output,
    xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta);

void accurate_softmax_forward_fp16(
    ::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
    xhcl::format_tag format, xhcl::buffer &input, xhcl::buffer &output,
    xhcl::ops::softmax_params &softmax_params, void *alpha, void *beta);

void log_softmax_forward_fp32(::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
                              xhcl::format_tag format,
                              xhcl::buffer &input, xhcl::buffer &output,
                              xhcl::ops::softmax_params &softmax_params,
                              void *alpha, void *beta);

void log_softmax_forward_fp16(::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
                              xhcl::format_tag format,
                              xhcl::buffer &input, xhcl::buffer &output,
                              xhcl::ops::softmax_params &softmax_params,
                              void *alpha, void *beta);

}  // namespace softmax_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_softmax_IMPL_HPP__

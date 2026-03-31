#ifndef __SYCL_ACTIVATION_IMPL_HPP__
#define __SYCL_ACTIVATION_IMPL_HPP__

#include "common_impl.hpp"
#include "ops.hpp"
#include "ops_impl.hpp"
#include "tensor_common.hpp"

#define MAX_GROUP_SIZE 1024
#define MAX_GROUP_NUM 256

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class sycl_activation_buffer : public activation_impl {
 public:
  virtual void relu_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input, xhcl::buffer &output,
                            void *alpha, void *beta);

  virtual void silu_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input, xhcl::buffer &output,
                            void *alpha, void *beta);

  virtual void sigmoid_forward(const xhcl::handle::stream &stream,
                               xhcl::buffer &input, xhcl::buffer &output,
                               void *alpha, void *beta);

  virtual void gelu_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input, xhcl::buffer &output,
                            void *alpha, void *beta);

  virtual void tanh_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input, xhcl::buffer &output,
                            void *alpha, void *beta);
};

class sycl_activation_tensor : public activation_impl {
 public:
  virtual void relu_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta);

  virtual void gelu_forward(xhcl::handle &handle,
                            xhcl::tensor &input_tensor,
                            xhcl::tensor &output_tensor, void *alpha,
                            void *beta);
};

namespace activation_base {

void relu_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);
void relu_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);

void gelu_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);
void gelu_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);

void sigmoid_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
                          xhcl::buffer &output, void *alpha, void *beta);
void sigmoid_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
                          xhcl::buffer &output, void *alpha, void *beta);

void silu_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);
void silu_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);

void tanh_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);
void tanh_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
                       xhcl::buffer &output, void *alpha, void *beta);
}  // namespace activation_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ACTIVATION_IMPL_HPP__

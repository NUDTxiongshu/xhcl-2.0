#ifndef __SYCL_OTHERS_BUFFER_IMPL_HPP__
#define __SYCL_OTHERS_BUFFER_IMPL_HPP__

#include "common_impl.hpp"
#include "ops.hpp"
#include "ops_impl.hpp"
#include "tensor_common.hpp"

namespace xhcl {
namespace ops {

// SYCL is the base impl.

class sycl_others_buffer : public others_impl {
 public:
  virtual void clamp_forward(const xhcl::handle::stream &stream,
                             xhcl::buffer &tensor, void *lower_limit,
                             void *upper_limit);

  virtual void rsub_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input0, xhcl::buffer &input1,
                            xhcl::buffer &output, void *alpha);

  /* Droupout USM Version */
  //   virtual void dropout_forward(const xhcl::handle::stream &stream,
  //                                xhcl::buffer &input, xhcl::buffer
  //                                &output, double p);
};

namespace others_base {
void clamp_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &tensor,
                        void *lower_limit, void *upper_limit);
void clamp_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &tensor,
                        void *lower_limit, void *upper_limit);

void rsub_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &input1, xhcl::buffer &output,
                       void *alpha);
void rsub_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &input1, xhcl::buffer &output,
                       void *alpha);

/* Droupout USM Version */
// void dropout_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input,
//                           xhcl::buffer &output, double p);
// void dropout_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input,
//                           xhcl::buffer &output, double p);

}  // namespace others_base

class sycl_dropout_tensor : public dropout_impl {
 public:
  virtual void dropout_forward(xhcl::handle &handle,
                               xhcl::tensor &input_tensor,
                               xhcl::tensor &tag_tensor, double p);
};
namespace dropout_base {
void dropout_forward_fp32(::sycl::queue *sycl_queue,
                          ::sycl::buffer<float> *input_buffer,
                          ::sycl::buffer<bool> *tag_buffer, const size_t size,
                          double p);

void dropout_forward_fp16(::sycl::queue *sycl_queue,
                          ::sycl::buffer<::sycl::half> *input_buffer,
                          ::sycl::buffer<bool> *tag_buffer, const size_t size,
                          double p);

}  // namespace dropout_base

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_OTHERS_IMPL_HPP__

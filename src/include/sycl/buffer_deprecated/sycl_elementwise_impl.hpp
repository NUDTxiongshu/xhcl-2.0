#ifndef __SYCL_ELEMENTWISE_IMPL_HPP__
#define __SYCL_ELEMENTWISE_IMPL_HPP__

#include "common_impl.hpp"
#include "ops.hpp"
#include "ops_impl.hpp"
#include "tensor_common.hpp"

namespace xhcl {
namespace ops {

// SYCL is the base impl.
class sycl_elementwise_buffer : public elementwise_impl {
 public:
  virtual void mul_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &input1,
                           xhcl::buffer &output, void *alpha0, void *alpha1,
                           void *beta);

  virtual void add_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &input1,
                           xhcl::buffer &output, void *alpha0, void *alpha1,
                           void *beta);

  virtual void sub_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &input1,
                           xhcl::buffer &output, void *alpha0, void *alpha1,
                           void *beta);

  virtual void div_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &input1,
                           xhcl::buffer &output, void *alpha0, void *alpha1,
                           void *beta);

  virtual void pow_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &input1,
                           xhcl::buffer &output, void *alpha0, void *alpha1,
                           void *beta);

  virtual void maximum_forward(const xhcl::handle::stream &stream,
                               xhcl::buffer &input0, xhcl::buffer &input1,
                               xhcl::buffer &output, void *alpha0,
                               void *alpha1, void *beta);

  virtual void minimum_forward(const xhcl::handle::stream &stream,
                               xhcl::buffer &input0, xhcl::buffer &input1,
                               xhcl::buffer &output, void *alpha0,
                               void *alpha1, void *beta);

  virtual void eq_forward(const xhcl::handle::stream &stream,
                          xhcl::buffer &input0, xhcl::buffer &input1,
                          xhcl::buffer &output, void *alpha0, void *alpha1,
                          void *beta);

  virtual void gt_forward(const xhcl::handle::stream &stream,
                          xhcl::buffer &input0, xhcl::buffer &input1,
                          xhcl::buffer &output, void *alpha0, void *alpha1,
                          void *beta);

  virtual void lt_forward(const xhcl::handle::stream &stream,
                          xhcl::buffer &input0, xhcl::buffer &input1,
                          xhcl::buffer &output, void *alpha0, void *alpha1,
                          void *beta);

  virtual void ge_forward(const xhcl::handle::stream &stream,
                          xhcl::buffer &input0, xhcl::buffer &input1,
                          xhcl::buffer &output, void *alpha0, void *alpha1,
                          void *beta);

  virtual void bitwise_and_forward(const xhcl::handle::stream &stream,
                                   xhcl::buffer &input0,
                                   xhcl::buffer &input1,
                                   xhcl::buffer &output, void *alpha0,
                                   void *alpha1, void *beta);

  virtual void neg_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &output,
                           void *alpha0, void *alpha1, void *beta);

  virtual void reciprocal_forward(const xhcl::handle::stream &stream,
                                  xhcl::buffer &input0,
                                  xhcl::buffer &output, void *alpha0,
                                  void *alpha1, void *beta);

  virtual void max_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &output,
                           void *alpha0, void *alpha1, void *beta);

  virtual void min_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &output,
                           void *alpha0, void *alpha1, void *beta);

  virtual void divide_forward(const xhcl::handle::stream &stream,
                              xhcl::buffer &input0, xhcl::buffer &output,
                              void *alpha0, void *alpha1, void *beta);

  virtual void atan_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input0, xhcl::buffer &output,
                            void *alpha0, void *alpha1, void *beta);

  virtual void exp_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &output,
                           void *alpha0, void *alpha1, void *beta);

  virtual void log_forward(const xhcl::handle::stream &stream,
                           xhcl::buffer &input0, xhcl::buffer &output,
                           void *alpha0, void *alpha1, void *beta);

  virtual void sqrt_forward(const xhcl::handle::stream &stream,
                            xhcl::buffer &input0, xhcl::buffer &output,
                            void *alpha0, void *alpha1, void *beta);
};

namespace elementwise_base {
/*--------------------------BUFFER----------------------------------*/
void mul_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);
void mul_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);

void add_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);
void add_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);

void sub_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);
void sub_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);

void div_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);
void div_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);

void pow_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);
void pow_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &input1, xhcl::buffer &output,
                      void *alpha0, void *alpha1, void *beta);

void maximum_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                          xhcl::buffer &input1, xhcl::buffer &output,
                          void *alpha0, void *alpha1, void *beta);
void maximum_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                          xhcl::buffer &input1, xhcl::buffer &output,
                          void *alpha0, void *alpha1, void *beta);

void minimum_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                          xhcl::buffer &input1, xhcl::buffer &output,
                          void *alpha0, void *alpha1, void *beta);
void minimum_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                          xhcl::buffer &input1, xhcl::buffer &output,
                          void *alpha0, void *alpha1, void *beta);

void eq_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);
void eq_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);

void gt_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);
void gt_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);

void lt_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);
void lt_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);

void ge_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);
void ge_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                     xhcl::buffer &input1, xhcl::buffer &output,
                     void *alpha0, void *alpha1, void *beta);

void bitwise_and_forward_fp32(::sycl::queue *sycl_queue,
                              xhcl::buffer &input0, xhcl::buffer &input1,
                              xhcl::buffer &output, void *alpha0,
                              void *alpha1, void *beta);
void bitwise_and_forward_fp16(::sycl::queue *sycl_queue,
                              xhcl::buffer &input0, xhcl::buffer &input1,
                              xhcl::buffer &output, void *alpha0,
                              void *alpha1, void *beta);

void neg_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);
void neg_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);

void reciprocal_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                             xhcl::buffer &output, void *alpha0,
                             void *alpha1, void *beta);
void reciprocal_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                             xhcl::buffer &output, void *alpha0,
                             void *alpha1, void *beta);

void max_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);
void max_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);

void min_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);
void min_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);

void divide_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                         xhcl::buffer &output, void *alpha0, void *alpha1,
                         void *beta);
void divide_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                         xhcl::buffer &output, void *alpha0, void *alpha1,
                         void *beta);

void atan_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &output, void *alpha0, void *alpha1,
                       void *beta);
void atan_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &output, void *alpha0, void *alpha1,
                       void *beta);

void exp_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);
void exp_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);

void log_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);
void log_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                      xhcl::buffer &output, void *alpha0, void *alpha1,
                      void *beta);

void sqrt_forward_fp32(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &output, void *alpha0, void *alpha1,
                       void *beta);
void sqrt_forward_fp16(::sycl::queue *sycl_queue, xhcl::buffer &input0,
                       xhcl::buffer &output, void *alpha0, void *alpha1,
                       void *beta);
}  // namespace elementwise_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_ELEMENTWISE_IMPL_HPP__

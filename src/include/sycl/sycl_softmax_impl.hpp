#ifndef __SYCL_SOFTMAX_IMPL_HPP__
#define __SYCL_SOFTMAX_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

#define MIN_LIMIT -1000000.0

namespace xhcl {
namespace ops {

class softmax_fast_sycl : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_fast_sycl>();
  }
};

class softmax_accurate_sycl : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_accurate_sycl>();
  }
};

class softmax_log_sycl : public softmax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
            xhcl::tensor &input, xhcl::tensor &output, void *op_params,
            void *alpha, void *beta) override;
  static std::unique_ptr<softmax_factor> creator() {
    return std::make_unique<softmax_log_sycl>();
  }
};

void softmax_para_cal_fast(xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                           xhcl::ops::softmax_params *softmax_params);

void softmax_para_cal(xhcl::SoftmaxMode_t mode, xhcl::tensor &input,
                      xhcl::ops::softmax_params *softmax_params);

namespace softmax_base {
void fast_softmax_forward_fp32(::sycl::queue *queue,
                               xhcl::SoftmaxMode_t mode,
                               xhcl::format_tag format,
                               ::sycl::buffer<float> *input_buffer,
                               ::sycl::buffer<float> *output_buffer,
                               xhcl::ops::softmax_params *softmax_params,
                               void *alpha, void *beta);

void fast_softmax_forward_fp16(::sycl::queue *queue,
                               xhcl::SoftmaxMode_t mode,
                               xhcl::format_tag format,
                               ::sycl::buffer<::sycl::half> *input_buffer,
                               ::sycl::buffer<::sycl::half> *output_buffer,
                               xhcl::ops::softmax_params *softmax_params,
                               void *alpha, void *beta);

void accurate_softmax_forward_fp32(::sycl::queue *queue,
                                   xhcl::SoftmaxMode_t mode,
                                   xhcl::format_tag format,
                                   ::sycl::buffer<float> *input_buffer,
                                   ::sycl::buffer<float> *output_buffer,
                                   xhcl::ops::softmax_params *softmax_params,
                                   void *alpha, void *beta);

void accurate_softmax_forward_fp16(::sycl::queue *queue,
                                   xhcl::SoftmaxMode_t mode,
                                   xhcl::format_tag format,
                                   ::sycl::buffer<::sycl::half> *input_buffer,
                                   ::sycl::buffer<::sycl::half> *output_buffer,
                                   xhcl::ops::softmax_params *softmax_params,
                                   void *alpha, void *beta);

void log_softmax_forward_fp32(::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
                              xhcl::format_tag format,
                              ::sycl::buffer<float> *input_buffer,
                              ::sycl::buffer<float> *output_buffer,
                              xhcl::ops::softmax_params *softmax_params,
                              void *alpha, void *beta);

void log_softmax_forward_fp16(::sycl::queue *queue, xhcl::SoftmaxMode_t mode,
                              xhcl::format_tag format,
                              ::sycl::buffer<::sycl::half> *input_buffer,
                              ::sycl::buffer<::sycl::half> *output_buffer,
                              xhcl::ops::softmax_params *softmax_params,
                              void *alpha, void *beta);

}  // namespace softmax_base
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_softmax_IMPL_HPP__

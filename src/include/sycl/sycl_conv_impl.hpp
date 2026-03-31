#ifndef __SYCL_CONV_IMPL_HPP__
#define __SYCL_CONV_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace cnn {
// SYCL is the base impl

class direct_conv_sycl : public convolution_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &filter,
            xhcl::tensor &output, xhcl::cnn::conv_params &params, void *alpha,
            void *beta) override;
  static std::unique_ptr<convolution_factor> creator() {
    return std::make_unique<direct_conv_sycl>();
  }
};
class implicit_gemm_sycl : public convolution_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &filter,
            xhcl::tensor &output, xhcl::cnn::conv_params &params, void *alpha,
            void *beta) override;
  static std::unique_ptr<convolution_factor> creator() {
    return std::make_unique<implicit_gemm_sycl>();
  }
};

namespace cnn_base {
void direct_conv_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input_buf,
                      ::sycl::buffer<float> *filter_buf,
                      ::sycl::buffer<float> *out_buf,
                      xhcl::cnn::conv_params &params, void *alpha, void *beta);
void direct_conv_fp32_new(xhcl::handle &handle,
                          ::sycl::buffer<float> *input_buf,
                          ::sycl::buffer<float> *filter_buf,
                          ::sycl::buffer<float> *out_buf,
                          xhcl::cnn::conv_params &params, void *alpha,
                          void *beta);
void direct_conv_fp16(xhcl::handle &handle,
                      ::sycl::buffer<::sycl::half> *input_buf,
                      ::sycl::buffer<::sycl::half> *filter_buf,
                      ::sycl::buffer<::sycl::half> *out_buf,
                      xhcl::cnn::conv_params &params, void *alpha, void *beta);
void implicit_gemm_fp32(xhcl::handle &handle, ::sycl::buffer<float> *input_buf,
                        ::sycl::buffer<float> *filter_buf,
                        ::sycl::buffer<float> *out_buf,
                        xhcl::cnn::conv_params &params, void *alpha,
                        void *beta);
void implicit_gemm_fp16(xhcl::handle &handle,
                        ::sycl::buffer<::sycl::half> *input_buf,
                        ::sycl::buffer<::sycl::half> *filter_buf,
                        ::sycl::buffer<::sycl::half> *out_buf,
                        xhcl::cnn::conv_params &params, void *alpha,
                        void *beta);
#ifdef INT8_SUP
void direct_conv_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input_buf,
                      ::sycl::buffer<int8_t> *filter_buf,
                      ::sycl::buffer<int8_t> *out_buf,
                      xhcl::cnn::conv_params &params, void *alpha, void *beta);
void implicit_gemm_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *input_buf,
                        ::sycl::buffer<int8_t> *filter_buf,
                        ::sycl::buffer<int8_t> *out_buf,
                        xhcl::cnn::conv_params &params, void *alpha,
                        void *beta);
#endif
#ifdef BF16_SUP
void direct_conv_bf16(xhcl::handle &handle,
                      ::sycl::buffer<xhcl::bfloat16> *input_buf,
                      ::sycl::buffer<xhcl::bfloat16> *filter_buf,
                      ::sycl::buffer<xhcl::bfloat16> *out_buf,
                      xhcl::cnn::conv_params &params, void *alpha, void *beta);
void implicit_gemm_bf16(xhcl::handle &handle,
                        ::sycl::buffer<xhcl::bfloat16> *input_buf,
                        ::sycl::buffer<xhcl::bfloat16> *filter_buf,
                        ::sycl::buffer<xhcl::bfloat16> *out_buf,
                        xhcl::cnn::conv_params &params, void *alpha,
                        void *beta);
#endif
}  // namespace cnn_base
}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_GEMM_IMPL_HPP__

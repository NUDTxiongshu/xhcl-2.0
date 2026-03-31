#ifndef __SYCL_CONV_BACKWARD_DATA_IMPL_HPP__
#define __SYCL_CONV_BACKWARD_DATA_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace cnn {

class im2col_gemm_backward_data_sycl : public convolution_backward_data_factor {
 public:
  /**
   * @brief 卷积反向传播数据的 SYCL 实现。
   * 使用 Im2Col + GEMM 方法。
   */
  void impl(xhcl::handle &handle, xhcl::tensor &grad_output,
            xhcl::tensor &filter, xhcl::tensor &grad_input,
            xhcl::cnn::conv_params &params, void *alpha, void *beta) override;
            
  // 工厂创建函数，用于实例化此类
  static std::unique_ptr<convolution_backward_data_factor> creator() {
    return std::make_unique<im2col_gemm_backward_data_sycl>();
  }
};

namespace cnn_base {
void im2col_gemm_backward_data_fp32(xhcl::handle &handle,
                                    ::sycl::buffer<float> *grad_output_buf,
                                    ::sycl::buffer<float> *filter_buf,
                                    ::sycl::buffer<float> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_fp32_opt(xhcl::handle &handle,
                                    ::sycl::buffer<float> *grad_output_buf,
                                    ::sycl::buffer<float> *filter_buf,
                                    ::sycl::buffer<float> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_fp32_tiled(xhcl::handle &handle,
                                    ::sycl::buffer<float> *grad_output_buf,
                                    ::sycl::buffer<float> *filter_buf,
                                    ::sycl::buffer<float> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_fp16(xhcl::handle &handle,
                                    ::sycl::buffer<::sycl::half> *grad_output_buf,
                                    ::sycl::buffer<::sycl::half> *filter_buf,
                                    ::sycl::buffer<::sycl::half> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_fp16_tiled(xhcl::handle &handle,
                                          ::sycl::buffer<::sycl::half> *grad_output_buf,
                                          ::sycl::buffer<::sycl::half> *filter_buf,
                                          ::sycl::buffer<::sycl::half> *grad_input_buf,
                                          xhcl::cnn::conv_params &params, void *alpha,
                                          void *beta);

#ifdef INT8_SUP
void im2col_gemm_backward_data_int8(xhcl::handle &handle,
                                    ::sycl::buffer<int8_t> *grad_output_buf,
                                    ::sycl::buffer<int8_t> *filter_buf,
                                    ::sycl::buffer<int32_t> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_int8_tiled(xhcl::handle &handle,
                                          ::sycl::buffer<int8_t> *grad_output_buf,
                                          ::sycl::buffer<int8_t> *filter_buf,
                                          ::sycl::buffer<int32_t> *grad_input_buf,
                                          xhcl::cnn::conv_params &params, void *alpha,
                                          void *beta);
#endif

#ifdef BF16_SUP
void im2col_gemm_backward_data_bf16(xhcl::handle &handle,
                                    ::sycl::buffer<xhcl::bfloat16> *grad_output_buf,
                                    ::sycl::buffer<xhcl::bfloat16> *filter_buf,
                                    ::sycl::buffer<xhcl::bfloat16> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);

void im2col_gemm_backward_data_bf16_tiled(xhcl::handle &handle,
                                          ::sycl::buffer<xhcl::bfloat16> *grad_output_buf,
                                          ::sycl::buffer<xhcl::bfloat16> *filter_buf,
                                          ::sycl::buffer<xhcl::bfloat16> *grad_input_buf,
                                          xhcl::cnn::conv_params &params, void *alpha,
                                          void *beta);
#endif

#ifdef INT32_SUP
void im2col_gemm_backward_data_int32(xhcl::handle &handle,
                                    ::sycl::buffer<int32_t> *grad_output_buf,
                                    ::sycl::buffer<int32_t> *filter_buf,
                                    ::sycl::buffer<int32_t> *grad_input_buf,
                                    xhcl::cnn::conv_params &params, void *alpha,
                                    void *beta);
#endif

}  // namespace cnn_base

}  // namespace cnn
}  // namespace xhcl

#endif  // __SYCL_CONV_BACKWARD_DATA_IMPL_HPP__

#ifndef __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_FP16_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_FP16_IMPL_CPP__
#include "sycl_conv_backward_data_impl.hpp"
namespace xhcl { namespace cnn { namespace cnn_base {
// Restored file placeholder.
void im2col_gemm_backward_data_fp16_tiled(xhcl::handle &, ::sycl::buffer<::sycl::half> *, ::sycl::buffer<::sycl::half> *, ::sycl::buffer<::sycl::half> *, xhcl::cnn::conv_params &, void *, void *) {}

void im2col_gemm_backward_data_fp16(xhcl::handle &handle,
									::sycl::buffer<::sycl::half> *grad_output_buf,
									::sycl::buffer<::sycl::half> *filter_buf,
									::sycl::buffer<::sycl::half> *grad_input_buf,
									xhcl::cnn::conv_params &params, void *alpha,
									void *beta) {
  im2col_gemm_backward_data_fp16_tiled(handle, grad_output_buf, filter_buf,
									   grad_input_buf, params, alpha, beta);
}
}}}
#endif

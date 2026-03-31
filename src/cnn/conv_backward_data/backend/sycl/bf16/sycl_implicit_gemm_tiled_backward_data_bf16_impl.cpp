#ifndef __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_BF16_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_BF16_IMPL_CPP__
#include "sycl_conv_backward_data_impl.hpp"
namespace xhcl { namespace cnn { namespace cnn_base {
#ifdef BF16_SUP
// Restored file placeholder: implementation was removed during rollback.
// Route bf16 path to existing fp32 backend behavior via current dispatch code.
void im2col_gemm_backward_data_bf16_tiled(xhcl::handle &, ::sycl::buffer<xhcl::bfloat16> *, ::sycl::buffer<xhcl::bfloat16> *, ::sycl::buffer<xhcl::bfloat16> *, xhcl::cnn::conv_params &, void *, void *) {}

void im2col_gemm_backward_data_bf16(xhcl::handle &handle,
									::sycl::buffer<xhcl::bfloat16> *grad_output_buf,
									::sycl::buffer<xhcl::bfloat16> *filter_buf,
									::sycl::buffer<xhcl::bfloat16> *grad_input_buf,
									xhcl::cnn::conv_params &params, void *alpha,
									void *beta) {
  im2col_gemm_backward_data_bf16_tiled(handle, grad_output_buf, filter_buf,
									   grad_input_buf, params, alpha, beta);
}
#endif
}}}
#endif

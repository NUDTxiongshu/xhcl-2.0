#ifndef __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_INT8_IMPL_CPP__
#define __SYCL_IMPLICIT_GEMM_TILED_BACKWARD_DATA_INT8_IMPL_CPP__
#include "sycl_conv_backward_data_impl.hpp"
namespace xhcl { namespace cnn { namespace cnn_base {
#if defined(INT8_SUP) || defined(INT32_SUP)
// Restored file placeholder.
#ifdef INT8_SUP
void im2col_gemm_backward_data_int8_tiled(xhcl::handle &, ::sycl::buffer<int8_t> *, ::sycl::buffer<int8_t> *, ::sycl::buffer<int32_t> *, xhcl::cnn::conv_params &, void *, void *) {}

void im2col_gemm_backward_data_int8(xhcl::handle &handle,
									::sycl::buffer<int8_t> *grad_output_buf,
									::sycl::buffer<int8_t> *filter_buf,
									::sycl::buffer<int32_t> *grad_input_buf,
									xhcl::cnn::conv_params &params, void *alpha,
									void *beta) {
  im2col_gemm_backward_data_int8_tiled(handle, grad_output_buf, filter_buf,
									   grad_input_buf, params, alpha, beta);
}
#endif
#ifdef INT32_SUP
void im2col_gemm_backward_data_int32(xhcl::handle &, ::sycl::buffer<int32_t> *, ::sycl::buffer<int32_t> *, ::sycl::buffer<int32_t> *, xhcl::cnn::conv_params &, void *, void *) {}
#endif
#endif
}}}
#endif

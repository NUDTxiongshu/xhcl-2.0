#ifndef __OPS_GEMM_WRAPPER_CPP__
#define __OPS_GEMM_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_conv_impl.hpp"
#endif
#include "sycl_conv_impl.hpp"

namespace xhcl {
namespace cnn {
xhcl::cnn::conv_params conv_params_calc(xhcl::tensor &input,
                                        xhcl::tensor &filter, int h_pad,
                                        int w_pad, int h_stride, int w_stride) {
  xhcl::cnn::conv_params conv_params;
  // TODO(liuhao): if need transpose
  // ==============================

  // default input format == filter format
  conv_params.n = (input.t_desc->dims)[0];
  conv_params.h_pad = h_pad;
  conv_params.w_pad = w_pad;
  conv_params.h_stride = h_stride;
  conv_params.w_stride = w_stride;
  conv_params.c_out = (filter.t_desc->dims)[0];

  if (input.t_desc->ftag == xhcl::format_tag::NHWC) {
    conv_params.c_in = (input.t_desc->dims)[3];
    conv_params.in_h = (input.t_desc->dims)[1];
    conv_params.in_w = (input.t_desc->dims)[2];
  } else if (input.t_desc->ftag == xhcl::format_tag::NCHW) {
    conv_params.c_in = (input.t_desc->dims)[1];
    conv_params.in_h = (input.t_desc->dims)[2];
    conv_params.in_w = (input.t_desc->dims)[3];
  }
  if (filter.t_desc->ftag == xhcl::format_tag::NHWC) {
    conv_params.k_c = (filter.t_desc->dims)[3];
    conv_params.k_h = (filter.t_desc->dims)[1];
    conv_params.k_w = (filter.t_desc->dims)[2];
  } else if (filter.t_desc->ftag == xhcl::format_tag::NCHW) {
    conv_params.k_c = (filter.t_desc->dims)[1];
    conv_params.k_h = (filter.t_desc->dims)[2];
    conv_params.k_w = (filter.t_desc->dims)[3];
  }

  conv_params.out_h =
      (conv_params.in_h + h_pad * 2 - conv_params.k_h) / h_stride + 1;
  conv_params.out_w =
      (conv_params.in_w + w_pad * 2 - conv_params.k_w) / w_stride + 1;

  return conv_params;
}
}  // namespace cnn

}  // namespace xhcl

#endif  // __OPS_GEMM_WRAPPER_CPP__

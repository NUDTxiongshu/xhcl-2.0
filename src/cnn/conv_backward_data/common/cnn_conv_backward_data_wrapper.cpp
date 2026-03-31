#ifndef __OPS_GEMM_WRAPPER_CPP__
#define __OPS_GEMM_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_conv_impl.hpp"
#endif
#include "sycl_conv_impl.hpp"

namespace xhcl {
namespace cnn {
xhcl::cnn::conv_params conv_backward_data_params_calc(
    xhcl::tensor &grad_output, xhcl::tensor &filter, xhcl::tensor &grad_input,
    int h_pad, int w_pad, int h_stride, int w_stride) {
  xhcl::cnn::conv_params conv_params;


  // 1. 批大小 (N) - 来自 grad_input（与输入匹配）
  conv_params.n = (grad_input.t_desc->dims)[0];

  // 2. 填充和步幅
  conv_params.h_pad = h_pad;
  conv_params.w_pad = w_pad;
  conv_params.h_stride = h_stride;
  conv_params.w_stride = w_stride;

  // 3. 输出通道 (C_out) - 来自滤波器
  // 滤波器形状通常为 [C_out, C_in, K_h, K_w]
  conv_params.c_out = (filter.t_desc->dims)[0];

  // 4. 输入维度 (C_in, H_in, W_in) - 来自 grad_input
  if (grad_input.t_desc->ftag == xhcl::format_tag::NHWC) {
    conv_params.c_in = (grad_input.t_desc->dims)[3];
    conv_params.in_h = (grad_input.t_desc->dims)[1];
    conv_params.in_w = (grad_input.t_desc->dims)[2];
  } else if (grad_input.t_desc->ftag == xhcl::format_tag::NCHW) {
    conv_params.c_in = (grad_input.t_desc->dims)[1];
    conv_params.in_h = (grad_input.t_desc->dims)[2];
    conv_params.in_w = (grad_input.t_desc->dims)[3];
  }

  // 5. 内核维度 (K_c, K_h, K_w) - 来自滤波器
  if (filter.t_desc->ftag == xhcl::format_tag::NHWC) {
    conv_params.k_c = (filter.t_desc->dims)[3];
    conv_params.k_h = (filter.t_desc->dims)[1];
    conv_params.k_w = (filter.t_desc->dims)[2];
  } else if (filter.t_desc->ftag == xhcl::format_tag::NCHW) {
    conv_params.k_c = (filter.t_desc->dims)[1];
    conv_params.k_h = (filter.t_desc->dims)[2];
    conv_params.k_w = (filter.t_desc->dims)[3];
  }

  // 6. 输出维度 (H_out, W_out) - 来自 grad_output
  if (grad_output.t_desc->ftag == xhcl::format_tag::NHWC) {
    conv_params.out_h = (grad_output.t_desc->dims)[1];
    conv_params.out_w = (grad_output.t_desc->dims)[2];
  } else if (grad_output.t_desc->ftag == xhcl::format_tag::NCHW) {
    conv_params.out_h = (grad_output.t_desc->dims)[2];
    conv_params.out_w = (grad_output.t_desc->dims)[3];
  }

  return conv_params;
}
}  // namespace cnn

}  // namespace xhcl

#endif  // __OPS_GEMM_WRAPPER_CPP__

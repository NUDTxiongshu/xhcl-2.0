#ifndef __SYCL_FUNC_REGISTER_HPP__
#define __SYCL_FUNC_REGISTER_HPP__

#include "sycl_activation_impl.hpp"
#include "sycl_average_pool_impl.hpp"
#include "sycl_axpy_impl.hpp"
#include "sycl_conv_impl.hpp"
#include "sycl_conv_backward_data_impl.hpp"
#include "sycl_elementwise_impl.hpp"
#include "sycl_fusion_impl.hpp"
#include "sycl_gemm_impl.hpp"
#include "sycl_gemv_impl.hpp"
#include "sycl_histgram_impl.hpp"
#include "sycl_iamax_impl.hpp"
#include "sycl_linear_impl.hpp"
#include "sycl_matmul_impl.hpp"
#include "sycl_max_pool_impl.hpp"
#include "sycl_mean_impl.hpp"
#include "sycl_normalization_impl.hpp"
#include "sycl_others_impl.hpp"
#include "sycl_reduce_impl.hpp"
#include "sycl_remainder_impl.hpp"
#include "sycl_scal_impl.hpp"
#include "sycl_softmax_impl.hpp"
#include "sycl_swiglu_impl.hpp"
#include "sycl_arange_impl.hpp"

#define SYCL_CLASS(func_name) sycl_##func_name

namespace xhcl {

using namespace ops;
using namespace cnn;

void sycl_func_register() {
  FACT_EASY_REGIST(activation_factor, "relu", relu_sycl::creator);
  FACT_EASY_REGIST(activation_factor, "sigmoid", sigmoid_sycl::creator);
  FACT_EASY_REGIST(activation_factor, "tanh", tanh_sycl::creator);
  FACT_EASY_REGIST(activation_factor, "gelu", gelu_sycl::creator);
  FACT_EASY_REGIST(activation_factor, "silu", silu_sycl::creator);
  FACT_EASY_REGIST(swiglu_factor, "swiglu", swiglu_sycl::creator);

  /*axpy*/
  FACT_EASY_REGIST(axpy_factor, "axpy", axpy_sycl::creator);

  /*elementwise*/
  FACT_EASY_REGIST(elementwise_factor, "add", add_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "sub", sub_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "mul", mul_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "div", div_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "pow", pow_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "eq", eq_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "gt", gt_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "lt", lt_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "ge", ge_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_and",
                   bitwise_and_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_or",
                   bitwise_or_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_xor",
                   bitwise_xor_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_not",
                   bitwise_not_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_shift_left",
                   bitwise_shift_left_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "bitwise_shift_right",
                   bitwise_shift_right_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "neg", neg_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "reciprocal", reciprocal_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "max", max_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "min", min_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "maximum", maximum_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "minimum", minimum_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "divide", divide_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "atan", atan_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "exp", exp_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "log", log_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "sqrt", sqrt_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "cos", cos_sycl::creator);
  FACT_EASY_REGIST(elementwise_factor, "sin", sin_sycl::creator);
  /*mean*/
  FACT_EASY_REGIST(mean_factor, "mean_alldims_row",
                   mean_alldims_row_sycl::creator);
  FACT_EASY_REGIST(mean_factor, "mean_alldims_col",
                   mean_alldims_col_sycl::creator);
  FACT_EASY_REGIST(mean_factor, "mean_singledim_row",
                   mean_singledim_row_sycl::creator);
  FACT_EASY_REGIST(mean_factor, "mean_singledim_col",
                   mean_singledim_col_sycl::creator);

  /*dropout*/
  FACT_EASY_REGIST(dropout_factor, "dropout", dropout_sycl::creator);

  /*clamp*/
  FACT_EASY_REGIST(clamp_factor, "clamp", clamp_sycl::creator);

  /*clamp*/
  FACT_EASY_REGIST(rsub_factor, "rsub", rsub_sycl::creator);
  // fusion
  FACT_EASY_REGIST(fusion_factor, "addmm", addmm_sycl::creator);
  FACT_EASY_REGIST(fusion_factor, "bmm", bmm_sycl::creator);
  FACT_EASY_REGIST(fusion_factor, "addcmul", addcmul_sycl::creator);
  FACT_EASY_REGIST(fusion_factor, "addcdiv", addcdiv_sycl::creator);
  // avgpool
  FACT_EASY_REGIST(cnn::avgpool2d_factor, "avgpool2d",
                   cnn::avgpool2d_sycl::creator);
  // maxpool
  FACT_EASY_REGIST(cnn::maxpool2d_factor, "maxpool2d",
                   cnn::maxpool2d_sycl::creator);

  // convolution
  FACT_EASY_REGIST(cnn::convolution_factor, "direct_conv",
                   cnn::direct_conv_sycl::creator);
  FACT_EASY_REGIST(cnn::convolution_factor, "implicit_gemm",
                   cnn::implicit_gemm_sycl::creator);
  
  // convolution backward data
  FACT_EASY_REGIST(cnn::convolution_backward_data_factor, "im2col_gemm",
                   cnn::im2col_gemm_backward_data_sycl::creator);

  // gemm
  FACT_EASY_REGIST(gemm_factor, "gemm", gemm_sycl::creator);
  // gemv
  FACT_EASY_REGIST(gemv_factor, "gemv", gemv_sycl::creator);
  // histgram
  FACT_EASY_REGIST(histgram_factor, "histgram", histgram_sycl::creator);
  // iamax
  FACT_EASY_REGIST(iamax_factor, "iamax", iamax_sycl::creator);
  // linear
  FACT_EASY_REGIST(linear_factor, "linear", linear_sycl::creator);
  // matmul
  FACT_EASY_REGIST(matmul_factor, "matmul", matmul_sycl::creator);
  // batchnormal
  FACT_EASY_REGIST(normalization_factor, "batchnormal_inference",
                   batchnormal_inference_sycl::creator);
  FACT_EASY_REGIST(normalization_factor, "layernormal_inference",
                   layernormal_inference_sycl::creator);
  FACT_EASY_REGIST(normalization_factor, "batchnormal",
                   batchnormal_sycl::creator);
  FACT_EASY_REGIST(normalization_factor, "layernormal",
                   layernormal_sycl::creator);
  FACT_EASY_REGIST(normalization_factor, "rmsnormal",
                   rmsnormal_sycl::creator);
  /*remainder*/
  FACT_EASY_REGIST(remainder_factor, "remainder", remainder_sycl::creator);

  /*scal*/
  FACT_EASY_REGIST(scal_factor, "scal", scal_sycl::creator);

  /*softmax*/
  FACT_EASY_REGIST(softmax_factor, "softmax_fast", softmax_fast_sycl::creator);
  FACT_EASY_REGIST(softmax_factor, "softmax_accurate",
                   softmax_accurate_sycl::creator);
  FACT_EASY_REGIST(softmax_factor, "softmax_log", softmax_log_sycl::creator);

  /*reduce*/
  FACT_EASY_REGIST(reduce_factor, "reduce_add", reduce_add_sycl::creator);
  FACT_EASY_REGIST(reduce_factor, "reduce_argmax", reduce_argmax_sycl::creator);
  FACT_EASY_REGIST(reduce_factor, "reduce_and", reduce_and_sycl::creator);
  /*arange*/
  FACT_EASY_REGIST(arange_factor, "arange", arange_sycl::creator);
}

}  // namespace xhcl

#endif  // __SYCL_FUNC_REGISTER_HPP__

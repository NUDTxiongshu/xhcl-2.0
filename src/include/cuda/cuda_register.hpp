#ifndef __CUDA_FUNC_REGISTER_HPP__
#define __CUDA_FUNC_REGISTER_HPP__

#include "cuda_activation_impl.hpp"
#include "cuda_average_pool_impl.hpp"
#include "cuda_axpy_impl.hpp"
#include "cuda_conv_impl.hpp"
#include "cuda_conv_backward_data_impl.hpp"
#include "cuda_elementwise_impl.hpp"
#include "cuda_fusion_impl.hpp"
#include "cuda_gemm_impl.hpp"
#include "cuda_gemv_impl.hpp"
// #include "cuda_histgram_impl.hpp"
#include "cuda_iamax_impl.hpp"
#include "cuda_linear_impl.hpp"
#include "cuda_matmul_impl.hpp"
#include "cuda_mean_impl.hpp"
#include "cuda_normalization_impl.hpp"
#include "cuda_others_impl.hpp"
#include "cuda_reduce_impl.hpp"
#include "cuda_scal_impl.hpp"
#include "cuda_softmax_impl.hpp"
#include "cuda_swiglu_impl.hpp"
// #define CUDA_CLASS(func_name)cuda_##func_name

namespace xhcl {

using namespace ops;
using namespace cnn;

#ifdef NVIDIA_PLATFORM
void cuda_func_register() {
  /*activation*/
  // FACT_EASY_REGIST(activation_factor, "relu", relu_cuda::creator);
  // FACT_EASY_REGIST(activation_factor, "sigmoid", sigmoid_cuda::creator);
  // FACT_EASY_REGIST(activation_factor, "tanh", tanh_cuda::creator);

  /*axpy*/
  // FACT_EASY_REGIST(axpy_factor, "axpy", axpy_cuda::creator);

  /*elementwise*/
  // FACT_EASY_REGIST(elementwise_factor, "mul", mul_cuda::creator);
  // FACT_EASY_REGIST(elementwise_factor, "add", add_cuda::creator);
  // FACT_EASY_REGIST(elementwise_factor, "maximum", maximum_cuda::creator);
  // FACT_EASY_REGIST(elementwise_factor, "minimum", minimum_cuda::creator);
  // FACT_EASY_REGIST(elementwise_factor, "sqrt", sqrt_cuda::creator);

  /*mean*/
  // FACT_EASY_REGIST(mean_factor, "mean_alldims_row",
  //                  mean_alldims_row_cuda::creator);
  // FACT_EASY_REGIST(mean_factor, "mean_alldims_col",
  //                  mean_alldims_col_cuda::creator);

  /*dropout*/
  // FACT_EASY_REGIST(dropout_factor, "dropout", dropout_cuda::creator);
  // // fusion
  // FACT_EASY_REGIST(fusion_factor, "addmm", addmm_cuda::creator);
  // FACT_EASY_REGIST(fusion_factor, "bmm", bmm_cuda::creator);
  // // avgpool
  // FACT_EASY_REGIST(avgpool2d_factor, "avgpool2d", avgpool2d_cuda::creator);
  // // convolution
  // FACT_EASY_REGIST(convolution_factor, "direct_conv",
  //                  direct_conv_cuda::creator);
  FACT_EASY_REGIST(convolution_backward_data_factor, "direct_conv",
                   conv_bwd_data_cuda::creator);
  // FACT_EASY_REGIST(convolution_factor, "implicit_gemm",
  //                  implicit_gemm_cuda::creator);
  // gemm
  FACT_EASY_REGIST(gemm_factor, "gemm", gemm_cuda::creator);
  // gemv
  FACT_EASY_REGIST(gemv_factor, "gemv", gemv_cuda::creator);
  // // iamax
  // FACT_EASY_REGIST(iamax_factor, "iamax", iamax_cuda::creator);
  // linear
  // FACT_EASY_REGIST(linear_factor, "linear", linear_cuda::creator);
  // matmul
  // FACT_EASY_REGIST(matmul_factor, "matmul", matmul_cuda::creator);
  // batchnormal
  // FACT_EASY_REGIST(normalization_factor, "batchnormal_inference",
  //                  batchnormal_inference_cuda::creator);

  /*scal*/
  // FACT_EASY_REGIST(scal_factor, "scal", scal_cuda::creator);

  /*softmax*/
  // FACT_EASY_REGIST(softmax_factor, "softmax_fast",
  //                  softmax_fast_cuda::creator);
  // FACT_EASY_REGIST(softmax_factor, "softmax_accurate",
  //                  softmax_accurate_cuda::creator);
  // FACT_EASY_REGIST(softmax_factor, "softmax_log", softmax_log_cuda::creator);

  /*reduce_add*/
  // FACT_EASY_REGIST(reduce_factor, "reduce_add",
  //                  reduce_add_cuda::creator);

  /*histgram*/
  // FACT_EASY_REGIST(histgram_factor, "histgram",
  //                  histgram_cuda::creator);
  // FACT_EASY_REGIST(swiglu_factor, "swiglu", swiglu_cuda::creator);
}
#endif
}  // namespace xhcl

#endif  // __CUDA_FUNC_REGISTER_HPP__

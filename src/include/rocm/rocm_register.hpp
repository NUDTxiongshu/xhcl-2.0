#ifndef __ROCM_FUNC_REGISTER_HPP__
#define __ROCM_FUNC_REGISTER_HPP__

#include "rocm_activation_impl.hpp"
#include "rocm_axpy_impl.hpp"
#include "rocm_average_pool_impl.hpp"
#include "rocm_conv_impl.hpp"
#include "rocm_elementwise_impl.hpp"
#include "rocm_gemm_impl.hpp"
#include "rocm_gemv_impl.hpp"
#include "rocm_iamax_impl.hpp"
#include "rocm_linear_impl.hpp"
#include "rocm_matmul_impl.hpp"
#include "rocm_mean_impl.hpp"
#include "rocm_normalization_impl.hpp"
#include "rocm_others_impl.hpp"
#include "rocm_reduce_impl.hpp"
#include "rocm_scal_impl.hpp"
#include "rocm_softmax_impl.hpp"
#include "rocm_swiglu_impl.hpp"
namespace xhcl {

using namespace ops;
using namespace cnn;

#ifdef AMD_PLATFORM
void rocm_func_register() {
//    /*activation*/
//     FACT_EASY_REGIST(activation_factor, "relu", relu_rocm::creator);
//     FACT_EASY_REGIST(activation_factor, "sigmoid", sigmoid_rocm::creator);
//     FACT_EASY_REGIST(activation_factor, "tanh", tanh_rocm::creator);

//     /*axpy*/
//     FACT_EASY_REGIST(axpy_factor, "axpy", axpy_rocm::creator);
    
//     /*avgpool*/
//     FACT_EASY_REGIST(avgpool2d_factor, "avgpool2d", avgpool2d_rocm::creator);

//     /*convolution*/
//     FACT_EASY_REGIST(convolution_factor, "direct_conv", direct_conv_rocm::creator);
//     FACT_EASY_REGIST(convolution_factor, "implicit_gemm",
//                    implicit_gemm_rocm::creator);

//     /*elementwise*/
//     FACT_EASY_REGIST(elementwise_factor, "mul", mul_rocm::creator);
//     FACT_EASY_REGIST(elementwise_factor, "add", add_rocm::creator);
//     FACT_EASY_REGIST(elementwise_factor, "maximum", maximum_rocm::creator);
//     FACT_EASY_REGIST(elementwise_factor, "minimum", minimum_rocm::creator);
//     // FACT_EASY_REGIST(elementwise_factor, "sqrt", sqrt_rocm::creator);

//     /*dropout*/
//     FACT_EASY_REGIST(dropout_factor, "dropout", dropout_rocm::creator);

//     /*gemm*/ 
     FACT_EASY_REGIST(gemm_factor, "gemm", gemm_rocm::creator);
//     /*gemv*/ 
//     FACT_EASY_REGIST(gemv_factor, "gemv", gemv_rocm::creator);

//     /*iamax*/ 
//     FACT_EASY_REGIST(iamax_factor, "iamax", iamax_rocm::creator);
//     /*linear*/
//     FACT_EASY_REGIST(linear_factor, "linear", linear_rocm::creator);
//     /*matmul*/
//     FACT_EASY_REGIST(matmul_factor, "matmul", matmul_rocm::creator);

//     /*mean*/
//     FACT_EASY_REGIST(mean_factor, "mean_alldims_row",
//                     mean_alldims_row_rocm::creator);
//     FACT_EASY_REGIST(mean_factor, "mean_alldims_col",
//                     mean_alldims_col_rocm::creator);
//     FACT_EASY_REGIST(mean_factor, "mean_singledim_row",
//                     mean_singledim_row_rocm::creator);
//     FACT_EASY_REGIST(mean_factor, "mean_singledim_col",
//                     mean_singledim_col_rocm::creator);
//     /*batchnormal*/ 
//     FACT_EASY_REGIST(normalization_factor, "batchnormal_inference",
//                    batchnormal_inference_rocm::creator);

//     /*reduce_add*/ 
//     FACT_EASY_REGIST(reduce_factor, "reduce_add",
//                    reduce_add_rocm::creator);
    
//     /*scal*/
//     FACT_EASY_REGIST(scal_factor, "scal", scal_rocm::creator);
    
//     /*softmax*/
//     FACT_EASY_REGIST(softmax_factor, "softmax_fast",
//                     softmax_fast_rocm::creator);
//     FACT_EASY_REGIST(softmax_factor, "softmax_accurate",
//                     softmax_accurate_rocm::creator);
//     FACT_EASY_REGIST(softmax_factor, "softmax_log", softmax_log_rocm::creator);

        // FACT_EASY_REGIST(swiglu_factor, "swiglu", swiglu_rocm::creator);
}
#endif
}  // namespace xhcl

#endif  // __ROCM_FUNC_REGISTER_HPP__

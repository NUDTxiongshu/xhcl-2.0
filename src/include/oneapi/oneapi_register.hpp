#ifndef __ONEAPI_FUNC_REGISTER_HPP__
#define __ONEAPI_FUNC_REGISTER_HPP__

#include "oneapi_activation_impl.hpp"
#include "oneapi_conv_impl.hpp"
#include "oneapi_gemm_impl.hpp"
#include "oneapi_gemv_impl.hpp"
#include "oneapi_normalization_impl.hpp"
#include "oneapi_linear_impl.hpp"
#include "oneapi_swiglu_impl.hpp"

namespace xhcl {

using namespace ops;
using namespace cnn;

#ifdef INTEL_PLATFORM
void oneapi_func_register() {
   /*activation*/
    FACT_EASY_REGIST(activation_factor, "relu", relu_oneapi::creator);
    FACT_EASY_REGIST(activation_factor, "tanh", tanh_oneapi::creator);
    FACT_EASY_REGIST(activation_factor, "sigmoid", sigmoid_oneapi::creator);
    
    /*batchnormal*/
    FACT_EASY_REGIST(normalization_factor, "batchnormal",
                   batchnormal_oneapi::creator);
    // FACT_EASY_REGIST(normalization_factor, "layernormal",
    //                layernormal_oneapi::creator);
    // convolution
    FACT_EASY_REGIST(convolution_factor, "direct_conv",
                   direct_conv_oneapi::creator);
    /*gemm*/ 
    FACT_EASY_REGIST(gemm_factor, "gemm", gemm_oneapi::creator);
    /*gemv*/ 
    FACT_EASY_REGIST(gemv_factor, "gemv", gemv_oneapi::creator);

    // linear
    FACT_EASY_REGIST(linear_factor, "linear", linear_oneapi::creator);

    FACT_EASY_REGIST(swiglu_factor, "swiglu", swiglu_oneapi::creator);
}
#endif
}  // namespace xhcl

#endif  // __ONEAPI_FUNC_REGISTER_HPP__


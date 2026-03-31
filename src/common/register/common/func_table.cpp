#ifndef __FUNCTION_TABLE_CPP__
#define __FUNCTION_TABLE_CPP__

#include "xhcl/base.hpp"
#include "xhcl/xhcl.hpp"

// std::vector<std::string> sycl_func_table = {
//     "relu_forward",                  // RELU
//     "sigmoid_forward",               // SIGMOID
//     "batch_normalization_inference",  // BatchNorm
//     "dropout_forward",               // Dropout
//     "layer_normalization_inference",  // LayerNorm
//     "average_pool2d",                // Pool_average
//     "fast_softmax_forward",          // Softmax
//     "implicit_gemm",                 // Convolution
//     "reduceadd_forward",             // reduce_add
//     // "",                              // Concat
//     "matmul_base",                   // Matmul
//     "gelu_forward",                  // PointWise_Gelu
//     "mul_forward",                   // PointWise_Mul
//     "gemm_base",                     // gemm
//     "gemv_forward",                  // gemv
//     "axpy_forward",                  // axpy
//     "scal_forward",                  // scal
//     "iamax_forward",                 // iamax
//     "clamp_forward",                 // clamp_min
//     "linear_forward",                // linear
//     "addmm_forward",                 // addmm
//     "silu_forward",                  // silu
//     // "",                              // upsample_nearst2d
//     "bmm_forward",                   // bmm
//     // ""                               // index_select
// };

std::unordered_set<std::string> cudnn_func_table = {
    "relu_forward",
    "sigmoid_forward",
    "tanh_forward",
    "add_forward",
    "mul_forward",
    "minimum_forward",
    "maximum_forward",
    "sqrt_forward",
    "scal_forward",
    "fast_softmax_forward",
    "accurate_softmax_forward",
    "log_softmax_forward",
    "mean_alldims_row_forward",
    "mean_alldims_col_forward",
    "batch_normalization_inference",
    "average_pool2d",
    "dropout_forward",
    "reduceadd_forward",
    "implicit_gemm",
    "direct_conv",
};

#endif  // __FUNCTION_TABLE_CPP__

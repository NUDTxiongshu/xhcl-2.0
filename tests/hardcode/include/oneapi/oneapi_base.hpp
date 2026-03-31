#ifndef __ONEAPI_BASE_HPP__
#define __ONEAPI_BASE_HPP__

#include <CL/sycl.hpp>
// #include "oneapi/dnnl/dnnl.hpp"
// #include "oneapi/dnnl/dnnl_sycl.hpp"

namespace oneapi_base {

// template <typename T>
// void gemm_test(std::vector<T>& input, std::vector<T>& output,
//                 std::vector<T>& weight, int M, int N, int K);

void rmsnorm_oneapi(const float *d_input, const float *d_gamma, float *d_output,
                float epsilon, int n, int c);

}  // namespace oneapi_base

#endif  //  __ONEAPI_BASE_HPP__


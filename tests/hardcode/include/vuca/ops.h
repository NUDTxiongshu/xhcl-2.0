#pragma once

#include "/opt/vastai/vaststream/include/vnnl.hpp"
#include "/opt/vastai/vaststream/include/vaccrt_mem_management.h"
#include "/opt/vastai/vaststream/include/vaccrt_sdk.h"
#include "/opt/vastai/vaststream/include/half.h"

namespace vuca_base {
void gemm_vuca(float* A, float* C,
                float* B, int M, int N, int K);
                
void rmsnorm_vuca(const float *d_input, const float *d_gamma, float *d_output,
                float epsilon, int n, int c);

}  // namespace vuca_base



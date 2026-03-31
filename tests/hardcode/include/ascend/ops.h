#pragma once

#include "/usr/local/Ascend/ascend-toolkit/latest/include/acl/acl.h"
#include "/usr/local/Ascend/ascend-toolkit/latest/include/aclnnop/aclnn_gemm.h"
#include "/usr/local/Ascend/ascend-toolkit/latest/include/aclnnop/aclnn_rms_norm.h"

namespace ascend_base {
void gemm_ascend(const float* A, float* C,
                const float* B, int M, int N, int K);
                
void rmsnorm_ascend(const float *d_input, const float *d_gamma, float *d_output,
                float epsilon, int n, int c);

}  // namespace ascend_base



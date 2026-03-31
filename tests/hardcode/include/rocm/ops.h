#pragma once
#include <vector>
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>

namespace rocm_base {
void rmsnorm_rocm(const float* d_input,
                    const float* gamma,
                    float* d_output,
                    float epsilon,
                    int n, int c,
                    hipStream_t stream = nullptr);
}


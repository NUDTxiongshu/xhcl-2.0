#pragma once
#include <supa.h>
#include <sublas.h>
namespace supa_base {
void rmsnorm_supa(const float* d_input,
                    const float* gamma,
                    float* d_output,
                    float epsilon,
                    int n, int c,
                    suStream_t stream = nullptr);


void gemm_supa(const float* l_input, float* expected_output,
                const float* r_input, int M, int N, int K, 
                suStream_t stream = nullptr);
}


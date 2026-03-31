#pragma once
#include <vector>
#include <cuda_runtime.h>

namespace cuda_base {
void cos_cuda(const float* input,
             float* output,int size,
              cudaStream_t stream = nullptr);

void sin_cuda(const float* input,
             float* output,int size,
              cudaStream_t stream = nullptr);

void bitwise_and_cuda(const int * input0, const int * input1,
                    int* output, int size, cudaStream_t stream = nullptr);

template <typename T>
void histogram_cuda(const T* d_input, int size,
                    int* d_bins, int num_levels,
                    float lower_level, float upper_level,
                    float inv_bin_width,
                    cudaStream_t stream);

void rmsnorm_cuda(const float* d_input,
                    const float* gamma,
                    float* d_output,
                    float epsilon,
                    int n, int c,
                    cudaStream_t stream = nullptr);

void reduce_and_cuda(const int* input, int size, int* result,
                     cudaStream_t stream = nullptr);

void swiglu_cuda(float* input,float* weight,
              float* bias, float* output,
              float beta, int M, int N, int K, 
            cudaStream_t stream = nullptr);

void reduce_argmax_cuda(const float* input, int size, int* output,
            cudaStream_t stream = nullptr);
}


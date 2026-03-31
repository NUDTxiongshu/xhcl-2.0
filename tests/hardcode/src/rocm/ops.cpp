#include "../../include/rocm/ops.h"
#include "stdio.h"
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>

namespace rocm_base
{
__global__ void rms_normal_kernel(int n, int c, float epsilon, const float *input, const float *gamma, float *output)
{
    int idx = blockIdx.x * c;
    float accum = 0.0f;

    for (int i = threadIdx.x; i < c; i += blockDim.x)
    {
        accum += input[idx + i] * input[idx + i];
    }

    __shared__ float smem[256];
    smem[threadIdx.x] = accum;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i /= 2)
    {
        if (threadIdx.x < i)
            smem[threadIdx.x] += smem[threadIdx.x + i];
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        smem[threadIdx.x] /= c;
    }

    __syncthreads();

    for (int i = threadIdx.x; i < c; i += blockDim.x)
    {
        output[idx + i] = gamma[i] * input[idx + i] / (sqrtf(smem[0] + epsilon));
    }
}

void rmsnorm_rocm(
    const float *d_input,
    const float *d_gamma,
    float *d_output,
    float epsilon,
    int n, int c,
    hipStream_t stream)
{
    dim3 grid(n);
    dim3 block(256);

    rms_normal_kernel<<<grid, block, 0, stream>>>(
        n, c, epsilon, d_input, d_gamma, d_output);

    hipDeviceSynchronize();
}
}

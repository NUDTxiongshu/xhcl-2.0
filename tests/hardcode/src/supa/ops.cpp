#include "../../include/supa/ops.h"
#include "stdio.h"

namespace supa_base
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

void rmsnorm_supa(
    const float *input,
    const float *gamma,
    float *output,
    float epsilon,
    int n, int c,
    suStream_t stream)
{
    float* d_in, *d_out, *d_gamma;
    suMallocDevice((void **)&d_in, n*c * sizeof(float));
    suMallocDevice((void **)&d_out, n*c * sizeof(float));
    suMallocDevice((void **)&d_gamma, c * sizeof(float));

    suMemcpy(d_in, input, n*c  * sizeof(float), suMemcpyHostToDevice);
    suMemcpy(d_gamma, gamma, c  * sizeof(float), suMemcpyHostToDevice);

    dim3 grid(n);
    dim3 block(256);

    suLaunchKernel(rms_normal_kernel, grid, block, 0, stream,
        n, c, epsilon, d_in, d_gamma, d_out);

    suDeviceSynchronize();
    suMemcpy(output, d_out, n*c * sizeof(float), suMemcpyDeviceToHost);

    suFree(d_in);
    suFree(d_out);
    suFree(d_gamma);
    
}

void gemm_supa(const float* A, float* C,
                const float* B, int M, int N, int K, 
                suStream_t stream) {

    float* d_A, *d_B, *d_C;
    suMallocDevice((void **)&d_A, M * K * sizeof(float));
    suMallocDevice((void **)&d_B, K * N * sizeof(float));
    suMallocDevice((void **)&d_C, M * N * sizeof(float));

    (suMemcpy(d_A, A, M * K  * sizeof(float), suMemcpyHostToDevice));
    (suMemcpy(d_B, B, K * N * sizeof(float), suMemcpyHostToDevice));

    sublasHandle_t handle = nullptr;
    sublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;

    sublasSgemm(handle, SUBLAS_OP_N, SUBLAS_OP_N,
                                N, M, K, &alpha, d_B, N,
                                d_A, K, &beta, d_C, N);
    suDeviceSynchronize();
    suMemcpy(C, d_C, M * N * sizeof(float), suMemcpyDeviceToHost);

    (suFree(d_A));
    (suFree(d_B));
    (suFree(d_C));
    (sublasDestroy(handle));
}
}

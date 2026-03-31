#include "ops.h"
// #include <cuda_runtime.h>
#include "stdio.h"
namespace cuda_base
{

__global__ void cos_kernel(const float *input, float *output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        output[idx] = cosf(input[idx]);
    }
}

void cos_cuda(const float *input, float *output, int size,
                cudaStream_t stream)
{

    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    cos_kernel<<<blocks, threads, 0, stream>>>(input, output,
                                                size);

    cudaDeviceSynchronize();
}

__global__ void sin_kernel(const float *input, float *output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        output[idx] = sinf(input[idx]);
    }
}

void sin_cuda(const float *d_input, float *d_output,
                int size, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    sin_kernel<<<blocks, threads, 0, stream>>>(d_input, d_output, size);
    cudaDeviceSynchronize();
}

__global__ void bitwise_and_kernel(const int *input0, const int *input1,
                                    int *output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        output[idx] = input0[idx] & input1[idx];
    }
}

void bitwise_and_cuda(const int *d_input0, const int *d_input1, int *d_output,
                        int size, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    bitwise_and_kernel<<<blocks, threads, 0, stream>>>(d_input0, d_input1, d_output, size);
    cudaDeviceSynchronize();
}

template <typename T>
__global__ void histogram_kernel(const T *input, int size,
                                    int *bins, int num_levels,
                                    float lower_level, float upper_level,
                                    float inv_bin_width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        float value = static_cast<float>(input[idx]);
        if (value >= lower_level && value < upper_level)
        {
            float scaled = (value - lower_level) * inv_bin_width;
            int bin_idx = static_cast<int>(scaled);

            if (bin_idx < 0)
                bin_idx = 0;
            else if (bin_idx >= num_levels)
                bin_idx = num_levels - 1;

            atomicAdd(&bins[bin_idx], 1);
        }
    }
}

template <typename T>
void histogram_cuda(const T *d_input, int size,
                    int *d_bins, int num_levels,
                    float lower_level, float upper_level,
                    float inv_bin_width,
                    cudaStream_t stream)
{
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    histogram_kernel<<<blocks, threads, 0, stream>>>(
        d_input, size, d_bins,
        num_levels, lower_level, upper_level,
        inv_bin_width);
    cudaDeviceSynchronize();
}

template void histogram_cuda<float>(const float *, int, int *, int, float, float, float, cudaStream_t);
// template void histogram_cuda<double>(const double*, int, int*, int, float, float, float, cudaStream_t);
// template void histogram_cuda<int>(const int*, int, int*, int, float, float, float, cudaStream_t);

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

void rmsnorm_cuda(
    const float *d_input,
    const float *d_gamma,
    float *d_output,
    float epsilon,
    int n, int c,
    cudaStream_t stream)
{
    dim3 grid(n);
    dim3 block(256);

    rms_normal_kernel<<<grid, block, 0, stream>>>(
        n, c, epsilon, d_input, d_gamma, d_output);

    cudaDeviceSynchronize();
}

__global__ void reduce_and_kernel(const int *input, int size, int bases, int *block_results) {
    int tid = blockIdx.x * bases + threadIdx.x;
    __shared__ int shared_flags[256];

    int local = 0xffffffff;
    int tile = min(bases, size - blockIdx.x * bases);
    for (int idx = tid; idx < tile; idx += blockDim.x) {
        local = local && input[idx];
    }

    shared_flags[threadIdx.x] = local;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            shared_flags[threadIdx.x] = shared_flags[threadIdx.x] && shared_flags[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        block_results[blockIdx.x] = shared_flags[0];
    }
}

__global__ void reduce_and_kernel_final(int *block_results, int block_size, int* res) {
    int local = 0xffffffff;
    int tid = threadIdx.x;
    for (int i = tid; i < block_size; i += blockDim.x) {
        local = local && block_results[tid];
    }

    __shared__ int shared_flags[256];
    shared_flags[tid] = local;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared_flags[tid] = shared_flags[tid] && shared_flags[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        res[0] = shared_flags[0];
    }

}

void reduce_and_cuda(const int* d_input, int size, int* result,
                     cudaStream_t stream){
    int bases = 64;
    int blocks = (size + bases - 1) / bases;
    dim3 grid(blocks);
    dim3 block(64);
    int* partial =nullptr;
    cudaMalloc(&partial, blocks * sizeof(int));
    reduce_and_kernel<<<grid, block, 0, stream>>>(d_input, size, bases, partial);

    reduce_and_kernel_final<<<1, 256, 0, stream>>>(partial, blocks, result);
    cudaDeviceSynchronize();
    cudaFree(partial);
}

__global__ void swiglu_kernel(float* input,float* weight,
                                float* bias, float* output,
                                float beta, int M, int N, int K) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    float gate = 0, up = 0;

    if (i >= M || j >= N)
        return;

    for (int k = 0; k < K; ++k) {
        gate += (input[i * K + k]) * weight[k * (2*N) + j];
        up   += (input[i * K + k]) * weight[k * (2*N) + N + j];
    }
    
    gate += bias[j];
    up += bias[N + j];
    float silu = gate / (1.0f + expf(-gate));
    output[i * N + j] = silu * up;
}

void swiglu_cuda(float* input, float* weight,
              float* bias, float* output,
              float beta, int M, int N, int K, cudaStream_t stream) {
    int tile = 16;
    dim3 block(tile, tile, 1);
    dim3 grid((M + tile - 1) / tile, (N + tile - 1) / tile, 1);

    swiglu_kernel<<<grid, block, 0, stream>>>(input, weight, bias, output, beta, M, N, K);

    cudaDeviceSynchronize();
}


__global__ void reduce_argmax_kernel(const float *input, int size, int bases, int* idx, float* value) {
    int tid = blockIdx.x * bases + threadIdx.x;
    __shared__ int shared_idx[256];
    __shared__ float shared_value[256];

    int local_id = tid;
    float local_value = 0;
    int tile = min(bases, size - blockIdx.x * bases);

    for (int idx = tid; idx < blockIdx.x * bases + tile; idx += blockDim.x) {
        if (fabs(input[idx]) > local_value) {
            local_id = idx;
            local_value = fabs(input[idx]);
        }
    }

    shared_idx[threadIdx.x] = local_id;
    shared_value[threadIdx.x] = local_value;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (threadIdx.x < i) {
            bool place = shared_value[threadIdx.x] == shared_value[threadIdx.x + i] && shared_idx[threadIdx.x] > shared_idx[threadIdx.x + i];
            bool compare = shared_value[threadIdx.x] < shared_value[threadIdx.x + i];
            if (place || compare) {
                shared_value[threadIdx.x] = shared_value[threadIdx.x + i];
                shared_idx[threadIdx.x] = shared_idx[threadIdx.x + i];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        idx[blockIdx.x] = shared_idx[0];
        value[blockIdx.x] = shared_value[0];
    }
}

__global__ void reduce_argmax_kernel_final(int *idx, float* value, int block_size, int* res) {
    int tid = threadIdx.x;
    int local_id = idx[tid];
    float local_value = value[tid];

    for (int i = tid; i < block_size; i += blockDim.x) {
        bool place = local_value == value[i] && local_id < idx[i];
        bool compare = local_value < value[i];
        if (place || compare) {
            local_value = value[i];
            local_id = idx[i];
        }
    }
    
    __shared__ int shared_idx[256];
    __shared__ float shared_value[256];

    shared_idx[threadIdx.x] = local_id;
    shared_value[threadIdx.x] = local_value;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (threadIdx.x < i) {
            bool place = shared_value[threadIdx.x] == shared_value[threadIdx.x + i] && shared_idx[threadIdx.x] > shared_idx[threadIdx.x + i];
            bool compare = shared_value[threadIdx.x] < shared_value[threadIdx.x + i];
            if (place || compare) {
                shared_value[threadIdx.x] = shared_value[threadIdx.x + i];
                shared_idx[threadIdx.x] = shared_idx[threadIdx.x + i];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        res[0] = shared_idx[0];
    }
}

void reduce_argmax_cuda(const float* input, int size, int* output, cudaStream_t stream) {
    int bases = 256;
    int blocks = (size + bases - 1) / bases;
    dim3 grid(blocks);
    dim3 block(256);
    int* idx =nullptr;
    float* value =nullptr;
    cudaMalloc(&value, blocks * sizeof(float));
    cudaMalloc(&idx, blocks * sizeof(int));
    reduce_argmax_kernel<<<grid, block, 0, stream>>>(input, size, bases, idx, value);

    reduce_argmax_kernel_final<<<1, 256, 0, stream>>>(idx, value, blocks, output);
    cudaDeviceSynchronize();
    cudaFree(idx);
    cudaFree(value);
}

}

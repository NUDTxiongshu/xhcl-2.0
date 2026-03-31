#include <iostream>
#include <math.h>
#include <random>
#include <vector>

#include "doctest.h"
#include "nanobench.h"

#ifdef SUPA_DEVICE
#include "./include/supa/ops.h"
#endif

#if defined(VUCA_DEVICE)
#include "./include/vuca/ops.h"
#endif

#if defined(ASCEND_DEVICE)
#include "./include/ascend/ops.h"
#endif

bool allclose(const std::vector<float> &a, const std::vector<float> &b,
              float atol = 1e-6f, float rtol = 1e-5f)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
    {
        float diff = std::fabs(a[i] - b[i]);
        float threshold = atol + rtol * std::max(std::fabs(a[i]), std::fabs(b[i]));
        if (diff > threshold || std::isnan(diff))
        {
            std::cout << "Mismatch at index " << i << ": a=" << a[i] << ", b=" << b[i] << std::endl;
            return false;
        }
    }
    return true;
}

void rmsnorm_cpu(const std::vector<float> &input,
                 const std::vector<float> &gamma,
                 std::vector<float> &output, int rows, int cols,
                 float epsilon)
{

    for (int row = 0; row < rows; ++row)
    {
        float sum_sq = 0.0f;
        for (int col = 0; col < cols; ++col)
        {
            float val = input[row * cols + col];
            sum_sq += val * val;
        }
        float mean_sq = sum_sq / static_cast<float>(cols);
        float inv_rms = 1.0f / std::sqrt(mean_sq + epsilon);
        for (int col = 0; col < cols; ++col)
        {
            float normalized = input[row * cols + col] * inv_rms;
            output[row * cols + col] = normalized * gamma[col];
        }
    }
}

void init_data(std::vector<float>& A, float min=-10, float max=10) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(min, max);
    for (int i = 0; i < A.size(); i++)
        A[i] = dis(gen);
}

TEST_CASE("testing gemm accuracy")
{
    printf("-----gemm fp32 test-----\n");
    const int M = 128;
    const int N = 256;
    const int K = 128;
    std::vector<float> A(M*K);
    std::vector<float> B(N*K);
    init_data(A);
    init_data(B);
    
    std::vector<float> cpu_output(M * N, 0);
    std::vector<float> gpu_output(M * N, 0);

    for (int row = 0; row < M; ++row)
    {
        for (int col = 0; col < N; ++col)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                float a_val = A[row * K + k];
                float b_val = B[k * N + col];
                acc += a_val * b_val;
            }

            cpu_output[row * N + col] = acc;
        }
    }

#ifdef SUPA_DEVICE
    supa_base::gemm_supa(A.data(), gpu_output.data(), B.data(), M, N, K);
#elif defined(VUCA_DEVICE)
    vuca_base::gemm_vuca(A.data(), gpu_output.data(), B.data(), M, N, K);
#elif defined(ASCEND_DEVICE)
    ascend_base::gemm_ascend(A.data(), gpu_output.data(), B.data(), M, N, K);
#endif
    
    allclose(cpu_output, gpu_output);
}

TEST_CASE("testing rmsnormal accuracy")
{
    printf("-----rmsnorm fp32 test-----\n");
    int n = 1211;
    int c = 611;
    float epsilon = 1e-5;

    std::vector<float> input(n * c);
    std::vector<float> gamma(c);
    
    init_data(input);
    init_data(gamma);

    std::vector<float> output(n * c, 0);
    std::vector<float> output_gpu(n * c, 0);

#ifdef SUPA_DEVICE
    supa_base::rmsnorm_supa(input.data(), gamma.data(), output_gpu.data(), epsilon, n, c);
#elif defined(VUCA_DEVICE)
    vuca_base::rmsnorm_vuca(input.data(), gamma.data(), output_gpu.data(), epsilon, n, c);
#elif defined(ASCEND_DEVICE)
    ascend_base::rmsnorm_ascend(input.data(), gamma.data(), output_gpu.data(), epsilon, n, c);
#endif
    
    rmsnorm_cpu(input, gamma, output, n, c, epsilon);

    allclose(output, output_gpu);
}
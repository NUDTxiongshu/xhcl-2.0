#include <vector>
#include <math.h>
#include <iostream>

#include "doctest.h"
#include "nanobench.h"

#ifdef SUPA_DEVICE
#include "./include/supa/ops.h"
#elif defined(VUCA_DEVICE)
#include "./include/vuca/ops.h"
#elif defined(ASCEND_DEVICE)
#include "./include/ascend/ops.h"
#endif

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing gemm&supa performance")
{
    const int M = 2;
    const int N = 3;
    const int K = 4;
    int64_t size = M * N + M * K + N * K;
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str())
    {
        ankerl::nanobench::Bench b;
        ankerl::nanobench::Rng rng;

        b.title("rmsnormal size :" + std::to_string(size * 4 / 1024 / 1024) +
                " MB")
            .unit("float")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true);
        b.performanceCounters(true);

        std::vector<float> A;
        while (A.size() < M*K)
        {
            A.push_back(rng());
        }
        std::vector<float> B;
        while (B.size() < K*N)
        {
            B.push_back(rng());
        }
       
        std::vector<float> output(M*N, 0.0f);
        std::vector<float> compare_output(M*N, 0.0f);
#ifdef SUPA_DEVICE
        b.run("gemm_supa_fp32",
                [&]()
                { supa_base::gemm_supa(A.data(), output.data(), B.data(), M, N, K); });

        b.run("gemm_sycl_fp32",
                [&]()
                { supa_base::gemm_supa(A.data(), compare_output.data(), B.data(), M, N, K); });
#elif defined(VUCA_DEVICE)
        b.run("gemm_vuca_fp32",
                [&]()
                { vuca_base::gemm_vuca(A.data(), output.data(), B.data(), M, N, K); });

        b.run("gemm_sycl_fp32",
                [&]()
                { vuca_base::gemm_vuca(A.data(), compare_output.data(), B.data(), M, N, K); });
#elif defined(ASCEND_DEVICE)
        b.run("gemm_ascend_fp32",
                [&]()
                { ascend_base::gemm_ascend(A.data(), output.data(), B.data(), M, N, K); });

        b.run("gemm_sycl_fp32",
                [&]()
                { ascend_base::gemm_ascend(A.data(), compare_output.data(), B.data(), M, N, K); });
#endif
    }
}

TEST_CASE("testing rmsnormal&supa performance")
{
    std::vector<int> dimSize = {1, 1, 5, 6};
    int64_t size = dimSize[0] * dimSize[1] * dimSize[2] * dimSize[3];
    SUBCASE(("test_size is :" + std::to_string(size * 4 / 1024 / 1024) + "MB")
                .c_str())
    {
        ankerl::nanobench::Bench b;
        ankerl::nanobench::Rng rng;

        b.title("rmsnormal size :" + std::to_string(size * 4 / 1024 / 1024) +
                " MB")
            .unit("float")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true);
        b.performanceCounters(true);

        std::vector<float> input;
        while (input.size() < size)
        {
            input.push_back(rng());
        }
        float epsilon = 1e-5;
        int64_t N = dimSize[0];
        std::vector<float> output(size, 0.0f);
        std::vector<float> compare_output(size, 0.0f);
        std::vector<float> gamma(size / N, 1.0f);
        std::vector<float> var(N, 0.0f);

#ifdef SUPA_DEVICE
        b.run("rms_normal_supa_fp32",
                [&]()
                { supa_base::rmsnorm_supa(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });

        b.run("rms_normal_sycl_fp32",
                [&]()
                { supa_base::rmsnorm_supa(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });
#elif defined(VUCA_DEVICE)
        b.run("rms_normal_vuca_fp32",
                [&]()
                { vuca_base::rmsnorm_vuca(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });

        b.run("rms_normal_sycl_fp32",
                [&]()
                { vuca_base::rmsnorm_vuca(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });
#elif defined(ASCEND_DEVICE)
        b.run("rms_normal_ascend_fp32",
                [&]()
                { ascend_base::rmsnorm_ascend(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });

        b.run("rms_normal_sycl_fp32",
                [&]()
                { ascend_base::rmsnorm_ascend(input.data(), gamma.data(), output.data(),
                                        epsilon, N, size / N); });
#endif
        
    }
    
}
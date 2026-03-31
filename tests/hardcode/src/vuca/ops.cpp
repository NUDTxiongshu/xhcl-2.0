#include "../../include/vuca/ops.h"
#include "stdio.h"
#include <vector>
namespace vuca_base
{

void gemm_vuca(float* A, float* C,
                float* B, int M, int N, int K) {

    std::vector<uint16_t> A_fp16(M * K);
    std::vector<uint16_t> B_fp16(K * N);
    std::vector<uint16_t> C_fp16(M * N);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            A_fp16[i * K + j] = float_to_half_bits(A[i * K + j]);
            A[i * K + j] = half_bits_to_float(A_fp16[i * K + j]);
        }
    }

    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < N; ++j) {
            B_fp16[i * N + j] = float_to_half_bits(B[i * N + j]);
            B[i * N + j] = half_bits_to_float(B_fp16[i * N + j]);
        }
    }

    uint32_t dev = 0;

    vaccrtInitDevice(dev);
    vaccrtSetDevice(dev);

    vnnl::engine dlc_eng(vnnl::engine::kind::sv100, dev);
    vnnl::stream dlc_stream(dlc_eng);

    auto A_desc = vnnl::memory::desc({M, K}, {K, 1}, 0, vnnl::memory::data_type::f16, vnnl::memory::format_tag::YX);
    auto B_desc = vnnl::memory::desc({K, N}, {N, 1}, 0, vnnl::memory::data_type::f16, vnnl::memory::format_tag::YX);
    auto C_desc = vnnl::memory::desc({M, N}, {N, 1}, 0, vnnl::memory::data_type::f16, vnnl::memory::format_tag::YX);
    
    void* A_handle = nullptr;
    vaccrtMalloc(0, A_desc.get_size(), &A_handle);
    vnnl::memory A_dlc_mem = vnnl::memory(A_desc, dlc_eng, A_handle);
    void* B_handle = nullptr;
    vaccrtMalloc(0, B_desc.get_size(), &B_handle);
    vnnl::memory B_dlc_mem = vnnl::memory(B_desc, dlc_eng, B_handle);
    void* C_handle = nullptr;
    vaccrtMalloc(0, C_desc.get_size(), &C_handle);
    vnnl::memory C_dlc_mem = vnnl::memory(C_desc, dlc_eng, C_handle);

    vaccrtMemcpy(A_fp16.data(), A_desc.get_size(), A_handle, kHost2Ddr);
    vaccrtMemcpy(B_fp16.data(), B_desc.get_size(), B_handle, kHost2Ddr);

    std::unordered_map<int, vnnl::memory> args = {{VNNL_ARG_SRC_0, A_dlc_mem},
                                            {VNNL_ARG_WEIGHTS, B_dlc_mem},
                                            {VNNL_ARG_DST, C_dlc_mem}};
    auto op = vnnl::matmul(&dlc_stream, args, A_desc, B_desc, C_desc);
    uint64_t workspace_size = op.getWorkspaceSize();
    if (workspace_size > 0) {
        void* buffer_handle = NULL;
        vaccrtMalloc(0, workspace_size, &buffer_handle);
        auto buffer_desc =
            vnnl::memory::desc({(long)workspace_size}, {1}, 0, vnnl::memory::data_type::s8, vnnl::memory::format_tag::YX);
        vnnl::memory buffer_mem = vnnl::memory(buffer_desc, dlc_eng, buffer_handle);
        args.insert({VNNL_ARG_BUFFER_MEMORY, buffer_mem});
    }
    op.execute(args);

    dlc_stream.wait();

    size_t output_size = M * N * sizeof(__uint16_t);
    // size_t output_size = C_desc.get_size();
    // void* out_buffer = calloc(1, output_size);
    vaccrtMemcpy(C_handle, output_size, C_fp16.data(), kDdr2Host);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i * N + j] = half_bits_to_float(C_fp16[i * N + j]);
        }
    }
}

void rmsnorm_vuca(
    const float *d_input,
    const float *d_gamma,
    float *d_output,
    float epsilon,
    int n, int c)
{
    uint32_t dev = 0;

    vaccrtInitDevice(dev);
    vaccrtSetDevice(dev);

    vnnl::engine dlc_eng(vnnl::engine::kind::sv100, dev);
    vnnl::stream dlc_stream(dlc_eng);

    auto input_desc = vnnl::memory::desc({1, c, n}, {}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);
    auto gamma_desc = vnnl::memory::desc({c}, {}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);
    auto output_desc = vnnl::memory::desc({1, c, n}, {}, 0, vnnl::memory::data_type::f32, vnnl::memory::format_tag::YX);
    
    void* input_handle = nullptr;
    vaccrtMalloc(0, input_desc.get_size(), &input_handle);
    vnnl::memory input_dlc_mem = vnnl::memory(input_desc, dlc_eng, input_handle);
    void* gamma_handle = nullptr;
    vaccrtMalloc(0, gamma_desc.get_size(), &gamma_handle);
    vnnl::memory gamma_dlc_mem = vnnl::memory(gamma_desc, dlc_eng, gamma_handle);
    void* output_handle = nullptr;
    vaccrtMalloc(0, output_desc.get_size(), &output_handle);
    vnnl::memory output_dlc_mem = vnnl::memory(output_desc, dlc_eng, output_handle);

    vaccrtMemcpy(d_input, input_desc.get_size(), input_handle, kHost2Ddr);
    vaccrtMemcpy(d_gamma, gamma_desc.get_size(), gamma_handle, kHost2Ddr);

    void* var_handle = nullptr;
    vaccrtMalloc(0, input_desc.get_size(), &var_handle);
    vnnl::memory var_dlc_mem = vnnl::memory(input_desc, dlc_eng, var_handle);

    void* sigmoid_handle = nullptr;
    vaccrtMalloc(0, input_desc.get_size(), &sigmoid_handle);
    vnnl::memory sigmoid_dlc_mem = vnnl::memory(input_desc, dlc_eng, sigmoid_handle);

    // std::cout << "Create rmsnorm_forward op" << std::endl;
    std::unordered_map<int, vnnl::memory> args = {{VNNL_ARG_SRC_0, input_dlc_mem},
                                            {VNNL_ARG_SRC_1, gamma_dlc_mem},
                                            {VNNL_ARG_DST_0, output_dlc_mem},
                                            {VNNL_ARG_DST_1, sigmoid_dlc_mem},
                                            {VNNL_ARG_DST_2, var_dlc_mem}};
    auto op = vnnl::rmsnorm_forward(&dlc_stream, args, input_dlc_mem.get_desc(), gamma_dlc_mem.get_desc(),
                                output_dlc_mem.get_desc(), sigmoid_dlc_mem.get_desc(), var_dlc_mem.get_desc(), epsilon);
    uint64_t workspace_size = op.getWorkspaceSize();
    if (workspace_size > 0) {
        void* buffer_handle = NULL;
        vaccrtMalloc(0, workspace_size, &buffer_handle);
        auto buffer_desc =
            vnnl::memory::desc({(long)workspace_size}, {1}, 0, vnnl::memory::data_type::s8, vnnl::memory::format_tag::YX);
        vnnl::memory buffer_mem = vnnl::memory(buffer_desc, dlc_eng, buffer_handle);
        args.insert({VNNL_ARG_BUFFER_MEMORY, buffer_mem});
    }

    op.execute(args);
    dlc_stream.wait();

    size_t output_size = output_desc.get_size();
    void* out_buffer = calloc(1, output_size);
    vaccrtMemcpy(output_handle, output_size, d_output, kDdr2Host);
}


}

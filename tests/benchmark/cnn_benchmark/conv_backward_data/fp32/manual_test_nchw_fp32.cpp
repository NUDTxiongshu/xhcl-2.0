#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include "xhcl/xhcl.hpp"
#include "cuda/cuda_conv_backward_data_impl.hpp"

// Simple main function to run the test
int main() {
    xhcl::handle handle;

    // 1. Setup Dimensions for NCHW
    // Layout: N, C, H, W
    
    int N = 1;
    int C = 1; // Cin
    int K = 1; // Cout
    
    // GradOutput (Input to BackwardData): N, K, Hout, Wout
    int Hout = 2;
    int Wout = 2;
    
    // Filter: K, C, Kh, Kw
    int Kh = 2;
    int Kw = 2;

    int pad_h = 0;
    int pad_w = 0;
    int stride_h = 1;
    int stride_w = 1;

    // GradInput (Output of BackwardData): N, C, Hin, Win
    // Hin = (Hout - 1)*stride - 2*pad + Kh
    int Hin = (Hout - 1) * stride_h - 2 * pad_h + Kh; // (2-1)*1 + 2 = 3
    int Win = (Wout - 1) * stride_w - 2 * pad_w + Kw; // (2-1)*1 + 2 = 3
    
    // Adjust dimensions to keep them small but interesting
    // Let's stick to Hout=2, Wout=2 -> Hin=3, Win=3
    
    std::cout << "Test Dimensions (NCHW configuration):" << std::endl;
    std::cout << "Batch (N): " << N << std::endl;
    std::cout << "In Channels (C): " << C << std::endl;
    std::cout << "Out Channels (K): " << K << std::endl;
    std::cout << "GradOutput Size (Hout x Wout): " << Hout << " x " << Wout << std::endl;
    std::cout << "Filter Size (Kh x Kw): " << Kh << " x " << Kw << std::endl;
    std::cout << "GradInput Size (Hin x Win): " << Hin << " x " << Win << std::endl;

    // 2. Prepare Data
    // GradOutput (N, K, Hout, Wout)
    std::vector<float> grad_output_host(N * K * Hout * Wout);
    for(size_t i = 0; i < grad_output_host.size(); ++i) grad_output_host[i] = 1.0f * (i+1);
    // Values: 1, 2, 3, 4

    // Filter (K, C, Kh, Kw)
    std::vector<float> filter_host(K * C * Kh * Kw);
    for(size_t i = 0; i < filter_host.size(); ++i) filter_host[i] = 1.0f * (i+1);
    // Values: 1, 2, 3, 4
    
    std::vector<float> grad_input_host_sycl(N * C * Hin * Win, 0.0f);
    std::vector<float> grad_input_host_cuda(N * C * Hin * Win, 0.0f);

    // 3. Create Tensors with NCHW format
    std::vector<int64_t> grad_output_dims = {N, K, Hout, Wout};
    auto grad_output_ts = xhcl::tensor(handle, grad_output_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(grad_output_host.data(), grad_output_ts);

    std::vector<int64_t> filter_dims = {K, C, Kh, Kw};
    auto filter_ts = xhcl::tensor(handle, filter_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(filter_host.data(), filter_ts);

    std::vector<int64_t> grad_input_dims = {N, C, Hin, Win};
    auto grad_input_ts_sycl = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(grad_input_host_sycl.data(), grad_input_ts_sycl); // Init to 0

    auto grad_input_ts_cuda = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(grad_input_host_cuda.data(), grad_input_ts_cuda); // Init to 0

    handle.sync();

    // 4. Calculate Params
    auto conv_params = xhcl::cnn::conv_backward_data_params_calc(
          grad_output_ts, filter_ts, grad_input_ts_sycl, pad_h, pad_w, stride_h, stride_w);

    // 5. Run SYCL Implementation
    std::cout << "Running SYCL Conv Backward Data..." << std::endl;
    // Note: Assuming implementation selects NCHW implementation based on tensor format
    xhcl::cnn::convolution_backward_data conv_bwd(
          handle, grad_output_ts, filter_ts, grad_input_ts_sycl,
          xhcl::op_t::im2col_gemm, conv_params);
    
    conv_bwd.run();
    handle.sync();

    // 6. Run CUDA Implementation
    // CUDA implementation generally supports NCHW (CUDNN default) or we hope the wrapper does.
    std::cout << "Running CUDA Conv Backward Data..." << std::endl;
    xhcl::cnn::conv_bwd_data_cuda cuda_impl;
    cuda_impl.impl(handle, grad_output_ts, filter_ts, grad_input_ts_cuda, conv_params, nullptr, nullptr);
    handle.sync();

    // 7. Get Results
    xhcl::memcpy_d2h(grad_input_ts_sycl, grad_input_host_sycl.data());
    xhcl::memcpy_d2h(grad_input_ts_cuda, grad_input_host_cuda.data());

    // 8. Print and Verify
    int print_width = 8;
    int print_precision = 2;

    std::cout << std::fixed << std::setprecision(print_precision);

    auto print_matrix = [&](const std::string& name, const std::vector<float>& data, int H, int W) {
        std::cout << name << " (" << H << "x" << W << "):" << std::endl;
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = h * W + w;
                std::cout << std::setw(print_width) << data[idx] << " ";
            }
            std::cout << std::endl;
        }
    };

    print_matrix("SYCL Result", grad_input_host_sycl, Hin, Win);
    print_matrix("CUDA Result", grad_input_host_cuda, Hin, Win);

    std::cout << "Verification:" << std::endl;
    bool match = true;
    for(size_t i=0; i<grad_input_host_sycl.size(); ++i) {
        float diff = std::abs(grad_input_host_sycl[i] - grad_input_host_cuda[i]);
        if(diff > 1e-4) {
            std::cout << "Mismatch at index " << i << ": SYCL=" << grad_input_host_sycl[i] 
                      << ", CUDA=" << grad_input_host_cuda[i] << ", Diff=" << diff << std::endl;
            match = false;
        }
    }

    if(match) {
        std::cout << "SUCCESS: SYCL match CUDA results." << std::endl;
    } else {
        std::cout << "FAILURE: Results mismatch." << std::endl;
    }

    return 0;
}

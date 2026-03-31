#include <iostream>
#include <vector>
#include <cmath>
#include "xhcl/xhcl.hpp"
#include "cuda/cuda_conv_backward_data_impl.hpp"

// Simple main function to run the test
int main() {
    xhcl::handle handle;

    // 1. Setup Dimensions
    // GradOutput: 1x1x2 (N, H, W, C) -> N=1, H=1, W=2, C=1
    int N = 1;
    int Cout = 1;
    int Hout = 1;
    int Wout = 2;

    // Filter: 1x2x3x1 (Cout, Kh, Kw, Cin) -> Cout=1, Kh=2, Kw=3, Cin=1
    int Cin = 1;
    int Kh = 2;
    int Kw = 3;

    // Input (GradInput) Dimensions
    // Assuming stride=1, pad=0
    int stride = 1;
    int pad = 0;
    int Hin = (Hout - 1) * stride - 2 * pad + Kh; // (1-1)*1 - 0 + 2 = 2
    int Win = (Wout - 1) * stride - 2 * pad + Kw; // (2-1)*1 - 0 + 3 = 4
    
    std::cout << "Dimensions:" << std::endl;
    std::cout << "GradOutput: " << N << "x" << Hout << "x" << Wout << "x" << Cout << std::endl;
    std::cout << "Filter: " << Cout << "x" << Kh << "x" << Kw << "x" << Cin << std::endl;
    std::cout << "GradInput (Expected): " << N << "x" << Hin << "x" << Win << "x" << Cin << std::endl;

    // 2. Prepare Data
    std::vector<float> grad_output_host = {1.0f, 2.0f}; // 1, 2
    std::vector<float> filter_host = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; // 1, 2, 3; 4, 5, 6
    std::vector<float> grad_input_host_sycl(N * Hin * Win * Cin, 0.0f);
    std::vector<float> grad_input_host_cuda(N * Hin * Win * Cin, 0.0f);

    // 3. Create Tensors
    std::vector<int64_t> grad_output_dims = {N, Hout, Wout, Cout};
    auto grad_output_ts = xhcl::tensor(handle, grad_output_dims, xhcl::type::FP32, xhcl::format_tag::NHWC);
    xhcl::memcpy_h2d(grad_output_host.data(), grad_output_ts);

    std::vector<int64_t> filter_dims = {Cout, Kh, Kw, Cin};
    auto filter_ts = xhcl::tensor(handle, filter_dims, xhcl::type::FP32, xhcl::format_tag::NHWC);
    xhcl::memcpy_h2d(filter_host.data(), filter_ts);

    std::vector<int64_t> grad_input_dims = {N, Hin, Win, Cin};
    auto grad_input_ts_sycl = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NHWC);
    xhcl::memcpy_h2d(grad_input_host_sycl.data(), grad_input_ts_sycl); // Initialize with 0

    auto grad_input_ts_cuda = xhcl::tensor(handle, grad_input_dims, xhcl::type::FP32, xhcl::format_tag::NHWC);
    xhcl::memcpy_h2d(grad_input_host_cuda.data(), grad_input_ts_cuda); // Initialize with 0

    handle.sync();

    // 4. Calculate Params
    auto conv_params = xhcl::cnn::conv_backward_data_params_calc(
          grad_output_ts, filter_ts, grad_input_ts_sycl, pad, pad, stride, stride);

    // 5. Run SYCL Implementation
    std::cout << "Running SYCL Conv Backward Data..." << std::endl;
    xhcl::cnn::convolution_backward_data conv_bwd(
          handle, grad_output_ts, filter_ts, grad_input_ts_sycl,
          xhcl::op_t::im2col_gemm, conv_params);
    
    conv_bwd.run();
    handle.sync();

    // 6. Run CUDA Implementation
    std::cout << "Running CUDA Conv Backward Data..." << std::endl;
    xhcl::cnn::conv_bwd_data_cuda cuda_impl;
    cuda_impl.impl(handle, grad_output_ts, filter_ts, grad_input_ts_cuda, conv_params, nullptr, nullptr);
    handle.sync();

    // 7. Get Results
    xhcl::memcpy_d2h(grad_input_ts_sycl, grad_input_host_sycl.data());
    xhcl::memcpy_d2h(grad_input_ts_cuda, grad_input_host_cuda.data());

    // 8. Print and Verify
    std::cout << "SYCL Result:" << std::endl;
    for (int h = 0; h < Hin; ++h) {
        for (int w = 0; w < Win; ++w) {
            int idx = h * Win + w;
            std::cout << grad_input_host_sycl[idx] << "\t";
        }
        std::cout << std::endl;
    }

    std::cout << "CUDA Result:" << std::endl;
    for (int h = 0; h < Hin; ++h) {
        for (int w = 0; w < Win; ++w) {
            int idx = h * Win + w;
            std::cout << grad_input_host_cuda[idx] << "\t";
        }
        std::cout << std::endl;
    }

    std::cout << "Expected:" << std::endl;
    std::cout << "1\t4\t7\t6" << std::endl;
    std::cout << "4\t13\t16\t12" << std::endl;

    return 0;
}

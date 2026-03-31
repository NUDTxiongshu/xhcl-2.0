#include <iostream>

#include "../../../cuda_base/include/cuda_base.hpp"
#include "cnn_benchmark.hpp"
#include "cpu_common.hpp"
#include "cudnn_benchmark.hpp"
#include "doctest.h"
#include "nanobench.h"
#include "xhcl/xhcl.hpp"
// #define ADDMUL_TEST_CASE

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<std::vector<int32_t>> shape_vec;
extern std::vector<int32_t> filter_kernel;

TEST_CASE("testing implicit_gemm fp32 NCHW") {
  for (auto shape : shape_vec) {
    int size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = Cin * 2;
    int kernel_size = 3;
    int Hk = kernel_size;
    int Wk = Hk;
    int bpe = 4;
    // for (auto kernel_size : filter_kernel) {
    std::string tile_info = "";
    if (size * 4 >= 1024 * 1024) {
      tile_info = tile_info + "NCHW | " +
                  std::to_string(size * 4 / 1024 / 1024) + " MB | " + +"[" +
                  std::to_string(N) + ", " + std::to_string(Cin) + ", " +
                  std::to_string(H) + ", " + std::to_string(W) + "]|" +
                  "kernel: " + std::to_string(kernel_size);
    } else if (size * 4 >= 1024) {
      tile_info = tile_info + "NCHW | " + std::to_string(size * 4 / 1024) +
                  " KB | " + "kernel: " + std::to_string(kernel_size);
    }

    SUBCASE(("implict_gemm test: " + tile_info).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title(tile_info)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      int filter_size = Cout * Cin * Hk * Wk;
      xhcl::handle handle;
      std::vector<float> input;
      std::vector<float> filter;

      while (input.size() < size) {
        input.push_back(rng());
      }

      while (filter.size() < filter_size) {
        filter.push_back(rng());
      }

      auto input_ts =
          xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      auto filter_ts =
          xhcl::tensor(handle, filter.data(), {Cout, Cin, Hk, Wk},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

      int Hout = conv_params.out_h;
      int Wout = conv_params.out_w;
      int Hstride = conv_params.h_stride;
      int Wstride = conv_params.w_stride;
      int Hpad = conv_params.h_pad;
      int Wpad = conv_params.w_pad;

      int output_size = N * Cout * Hout * Wout;
      std::vector<float> output(output_size, 0.0f);
      auto output_ts =
          xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_ts);
      xhcl::memcpy_h2d(filter.data(), filter_ts);

      xhcl::cnn::convolution implicit_gemm_ts(
          handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
          conv_params);

      // #ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      auto cudnn_data_type = CUDNN_DATA_FLOAT;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, N, Cin, H, W));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          outputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, N, Cout, Hout, Wout));

      cudnnFilterDescriptor_t filterDesc;
      CUDNN_CALL(cudnnCreateFilterDescriptor(&filterDesc));
      CUDNN_CALL(cudnnSetFilter4dDescriptor(
          filterDesc, cudnn_data_type, CUDNN_TENSOR_NCHW, Cout, Cin, Hk, Wk));

      cudnnConvolutionDescriptor_t convDesc;
      CUDNN_CALL(cudnnCreateConvolutionDescriptor(&convDesc));
      CUDNN_CALL(cudnnSetConvolution2dDescriptor(
          convDesc, Hpad, Wpad, Hstride, Wstride, 1, 1, CUDNN_CROSS_CORRELATION,
          CUDNN_DATA_FLOAT));

      cudnnMathType_t mathType = CUDNN_FMA_MATH;
      CUDNN_CALL(cudnnSetConvolutionMathType(convDesc, mathType))

      cudnnConvolutionFwdAlgo_t convAlgo = (cudnnConvolutionFwdAlgo_t)0;

      size_t work_size = 0;
      CUDNN_CALL(cudnnGetConvolutionForwardWorkspaceSize(
          cudnnHandle, inputDesc, filterDesc, convDesc, outputDesc, convAlgo,
          &work_size));

      void *extra;
      CUDA_CALL(cudaMalloc(reinterpret_cast<void **>(&extra), work_size));

      void *d_input, *d_filter, *d_output;

      CUDA_CALL(cudaMalloc(&d_input, size * bpe));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * bpe,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_filter, filter_size * bpe));
      CUDA_CALL(cudaMemcpy(d_filter, filter.data(), filter_size * bpe,
                           cudaMemcpyHostToDevice));

      CUDA_CALL(cudaMalloc(&d_output, output_size * bpe));

      float alpha = 1.0f;
      float beta = 0;

      b.run("implicit_gemm_gpu_fp32", [&]() {
        cudnnConvolutionForward(cudnnHandle, &alpha, inputDesc, d_input,
                                filterDesc, d_filter, convDesc, convAlgo, extra,
                                work_size, &beta, outputDesc, d_output);
        cudaDeviceSynchronize();
      });

      // 清理资源
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_filter));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(extra));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyFilterDescriptor(filterDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));

      b.run("implicit_gemm_sycl_fp32", [&]() {
        implicit_gemm_ts.run();
        handle.sync();
      });

      handle.destroy();
    }
    //}
  }
}

TEST_CASE("testing implicit_gemm fp16 NCHW") {
  for (auto shape : shape_vec) {
    int size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    int N = shape[0];
    int Cin = shape[1];
    int H = shape[2];
    int W = shape[3];
    int Cout = Cin * 2;
    int kernel_size = 3;
    int Hk = kernel_size;
    int Wk = Hk;
    int bpe = 2;
    // for (auto kernel_size : filter_kernel) {
    std::string tile_info = "";
    if (size * 4 >= 1024 * 1024) {
      tile_info = tile_info + "NCHW | " +
                  std::to_string(size * bpe / 1024 / 1024) + " MB | " + +"[" +
                  std::to_string(N) + ", " + std::to_string(Cin) + ", " +
                  std::to_string(H) + ", " + std::to_string(W) + "]|" +
                  "kernel: " + std::to_string(kernel_size);
    } else if (size * 4 >= 1024) {
      std::to_string(size * bpe / 1024) + " KB | " + +"[" + std::to_string(N) +
          ", " + std::to_string(Cin) + ", " + std::to_string(H) + ", " +
          std::to_string(W) + "]|" + "kernel: " + std::to_string(kernel_size);
    }

    SUBCASE(("implict_gemm test: " + tile_info).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title(tile_info)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      int filter_size = Cout * Cin * Hk * Wk;
      xhcl::handle handle;
      std::vector<half> input;
      std::vector<half> filter;

      while (input.size() < size) {
        input.push_back(rng() % 10 / 10.);
      }

      while (filter.size() < filter_size) {
        filter.push_back(rng() % 10 / 10.);
      }

      auto input_ts =
          xhcl::tensor(handle, input.data(), {N, Cin, H, W},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);

      auto filter_ts =
          xhcl::tensor(handle, filter.data(), {Cout, Cin, Hk, Wk},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);

      auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

      int Hout = conv_params.out_h;
      int Wout = conv_params.out_w;
      int Hstride = conv_params.h_stride;
      int Wstride = conv_params.w_stride;
      int Hpad = conv_params.h_pad;
      int Wpad = conv_params.w_pad;

      int output_size = N * Cout * Hout * Wout;
      std::vector<half> output(output_size, 0.0f);
      auto output_ts =
          xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_ts);
      xhcl::memcpy_h2d(filter.data(), filter_ts);

      xhcl::cnn::convolution implicit_gemm_ts(
          handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
          conv_params);

      // #ifdef CUDNN_BENCHMARK
      cudnnHandle_t cudnnHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));

      auto cudnn_data_type = CUDNN_DATA_HALF;

      // 创建和设置输入和输出张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                            cudnn_data_type, N, Cin, H, W));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          outputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, N, Cout, Hout, Wout));

      cudnnFilterDescriptor_t filterDesc;
      CUDNN_CALL(cudnnCreateFilterDescriptor(&filterDesc));
      CUDNN_CALL(cudnnSetFilter4dDescriptor(
          filterDesc, cudnn_data_type, CUDNN_TENSOR_NCHW, Cout, Cin, Hk, Wk));

      cudnnConvolutionDescriptor_t convDesc;
      CUDNN_CALL(cudnnCreateConvolutionDescriptor(&convDesc));
      CUDNN_CALL(cudnnSetConvolution2dDescriptor(
          convDesc, Hpad, Wpad, Hstride, Wstride, 1, 1, CUDNN_CROSS_CORRELATION,
          CUDNN_DATA_FLOAT));

      cudnnMathType_t mathType = CUDNN_FMA_MATH;
      CUDNN_CALL(cudnnSetConvolutionMathType(convDesc, mathType))

      cudnnConvolutionFwdAlgo_t convAlgo = (cudnnConvolutionFwdAlgo_t)0;

      size_t work_size = 0;
      CUDNN_CALL(cudnnGetConvolutionForwardWorkspaceSize(
          cudnnHandle, inputDesc, filterDesc, convDesc, outputDesc, convAlgo,
          &work_size));

      void *extra;
      CUDA_CALL(cudaMalloc(reinterpret_cast<void **>(&extra), work_size));

      void *d_input, *d_filter, *d_output;

      CUDA_CALL(cudaMalloc(&d_input, size * bpe));
      CUDA_CALL(cudaMemcpy(d_input, input.data(), size * bpe,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMalloc(&d_filter, filter_size * bpe));
      CUDA_CALL(cudaMemcpy(d_filter, filter.data(), filter_size * bpe,
                           cudaMemcpyHostToDevice));

      CUDA_CALL(cudaMalloc(&d_output, output_size * bpe));

      float alpha = 1.0f;
      float beta = 0;

      b.run("implicit_gemm_gpu_fp16", [&]() {
        cudnnConvolutionForward(cudnnHandle, &alpha, inputDesc, d_input,
                                filterDesc, d_filter, convDesc, convAlgo, extra,
                                work_size, &beta, outputDesc, d_output);
        cudaDeviceSynchronize();
      });

      // 清理资源
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_filter));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(extra));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyFilterDescriptor(filterDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));

      b.run("implicit_gemm_sycl_fp16", [&]() {
        implicit_gemm_ts.run();
        handle.sync();
      });

      handle.destroy();
    }
    //}
  }
}

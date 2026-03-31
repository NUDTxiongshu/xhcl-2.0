#include <iostream>

#include "../../../cuda_base/include/cuda_base.hpp"
// #include "cpu_common.hpp"
#ifdef CUDA_PLATFORM
#include "cnn_benchmark.hpp"
#include "cudnn_benchmark.hpp"
#endif
#include "doctest.h"
#include "nanobench.h"
#include "xhcl/xhcl.hpp"
// #define CUDNN_BENCHMARK
#define AVGPOOL_BENCHMARK_FP32
// #define AVGPOOL_BENCHMARK_FP16

extern int32_t warmup;
extern int32_t epochs;

std::vector<int32_t> testSizes_bmm = {16, 32, 64, 128, 192, 256};
// std::vector<int32_t> testSizes_bmm = {8, 16, 24, 32};

// std::vector<std::vector<int64_t>> input_shape = {
//     {1, 3, 34, 34}, {1, 32, 34, 34}, {1, 64, 34, 34}, {1, 128, 34, 33},
//     {1, 64, 7, 7},  {1, 64, 15, 15}, {1, 64, 29, 29}, {1, 64, 63, 64}};

// std::vector<std::vector<int64_t>> kernel_shape = {
//     {1, 1, 2, 2}, {1, 1, 4, 4}, {1, 1, 8, 8}};

// std::vector<std::vector<int64_t>> stride_shape = {
//     {1, 1, 5, 5}, {1, 1, 5, 5}, {1, 1, 5, 5}};

// std::vector<std::vector<int64_t>> input_shape = {
//     {1, 3, 1024, 4096}, {1, 3, 512, 4096}, {1, 3, 256, 4096}, {1, 3, 256,
//     3072}, {1, 3, 256, 2048},  {1, 3, 256, 1024}, {1, 3, 128, 1024}, {1, 3,
//     128, 512}, {1, 3, 64, 512},    {1, 3, 64, 384},   {1, 3, 64, 256},   {1,
//     3, 32, 256}, {1, 3, 32, 128},    {1, 3, 16, 128}
//     //  {1, 3, 32, 64},
//     //  {1, 3, 32, 32},
//     //  {1, 3, 16, 32}
// };

std::vector<std::vector<int64_t>> input_shape = {
    {1, 128, 512, 512}, {1, 128, 448, 512}, {1, 128, 384, 512},
    {1, 128, 320, 512}, {1, 128, 288, 512}, {1, 128, 256, 512},
    {1, 128, 256, 256}, {1, 128, 224, 256}, {1, 128, 192, 256},
    {1, 128, 160, 256}, {1, 128, 128, 128}, {1, 128, 64, 128},
    {1, 128, 64, 64},   {1, 128, 32, 64}};

std::vector<std::vector<int64_t>> kernel_shape = {{1, 1, 3, 3}};

std::vector<std::vector<int64_t>> stride_shape = {{1, 1, 2, 2}};

#ifdef AVGPOOL_BENCHMARK_FP32
TEST_CASE("benchmark testing avgpool float&cudnn ") {
  for (int kk = 0; kk < kernel_shape.size(); kk++) {
    for (int ii = 0; ii < input_shape.size(); ii++) {
      auto i_shape = input_shape[ii];
      auto k_shape = kernel_shape[kk];
      auto s_shape = stride_shape[kk];
      xhcl::dims o_shape =
          xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
      int i_size = 1, k_size = 1, s_size = 1, o_size = 1;

      for (int i = 0; i < i_shape.size(); i++) {
        i_size *= i_shape[i];
        k_size *= k_shape[i];
        s_size *= s_shape[i];
        o_size *= o_shape[i];
      }

      SUBCASE(
          ("test_size is :" + std::to_string(i_size * 4 / 1024 / 1024) + "MB")
              .c_str()) {
        ankerl::nanobench::Bench b;
        ankerl::nanobench::Rng rng;
        b.title("avgpool size :" + std::to_string(i_size * 4 / 1024 / 1024) +
                " MB")
            .unit("float")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true)
            .epochIterations(200);
        b.performanceCounters(true);

        xhcl::handle handle;
        std::vector<float> input(i_size, 0.0f);
        std::vector<float> output(o_size, 0.0f);
        for (int i = 0; i < i_size; i++) {
          input[i] = rng();
        }

        auto i_tensor =
            xhcl::tensor(handle, input.data(), i_shape, xhcl::type::FP32,
                            xhcl::format_tag::NCHW);

        auto o_tensor =
            xhcl::tensor(handle, output.data(), o_shape, xhcl::type::FP32,
                            xhcl::format_tag::NCHW);

        xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d,
                                         i_tensor, o_tensor, k_shape, s_shape);
        // float alpha = 1.0;
        // float beta = 0;
#ifdef CUDNN_BENCHMARK
        cudnnHandle_t cudnn_handle;
        int padding_x = 0;
        int padding_y = 0;
        CUDNN_CALL(cudnnCreate(&cudnn_handle));
        // Create tensor descriptors
        cudnnTensorDescriptor_t input_descriptor, output_descriptor;

        CUDNN_CALL(cudnnCreateTensorDescriptor(&input_descriptor));
        // Set tensor descriptor for input
        CUDNN_CALL(cudnnSetTensor4dDescriptor(
            input_descriptor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, i_shape[0],
            i_shape[1], i_shape[2], i_shape[3]));

        float *d_input, *d_output;
        CUDA_CALL(cudaMalloc(&d_input, i_size * sizeof(float)));
        CUDA_CALL(cudaMalloc(&d_output, o_size * sizeof(float)));
        CUDA_CALL(cudaMemcpy(d_input, input.data(), i_size * sizeof(float),
                             cudaMemcpyHostToDevice));

        // Calculate output dimensions

        // Set tensor descriptor for output
        CUDNN_CALL(cudnnCreateTensorDescriptor(&output_descriptor));
        CUDNN_CALL(cudnnSetTensor4dDescriptor(
            output_descriptor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, o_shape[0],
            o_shape[1], o_shape[2], o_shape[3]));

        // Set pooling descriptor for average pooling
        cudnnPoolingDescriptor_t pooling_descriptor;
        cudnnCreatePoolingDescriptor(&pooling_descriptor);
        cudnnSetPooling2dDescriptor(
            pooling_descriptor, CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
            CUDNN_PROPAGATE_NAN, k_shape[2], k_shape[3], padding_y, padding_x,
            s_shape[2], s_shape[3]);

        // Perform pooling
        float alpha = 1.0f;
        float beta = 0.0f;

        // 创建和设置输入和输出张量描述符
        // int cnt_cudnn = 0;
        b.run("avgpool_cudnn_gpu_fp32", [&]() {
          cudnnPoolingForward(cudnn_handle, pooling_descriptor, &alpha,
                              input_descriptor, d_input, &beta,
                              output_descriptor, d_output);
        });
        // Cleanup
        cudnnDestroyPoolingDescriptor(pooling_descriptor);
        CUDA_CALL(cudaMemcpy(output.data(), d_output, o_size * sizeof(float),
                             cudaMemcpyDeviceToHost));

        CUDNN_CALL(cudnnDestroyTensorDescriptor(input_descriptor));
        CUDNN_CALL(cudnnDestroyTensorDescriptor(output_descriptor));
        CUDNN_CALL(cudnnDestroy(cudnn_handle));
        CUDA_CALL(cudaFree(d_input));
#else
        //   b.run("addmm_cudnn_sycl_fp32",
        //         [&]() { cpu_base::add(input0, input1, compare_output); });
#endif
        b.run("avgpool_cudnn_sycl_fp32", [&]() {
          // cnt++;
          avgpool.run();
        });
        handle.sync();

        handle.destroy();
      }
    }
  }
}
#endif

#ifdef AVGPOOL_BENCHMARK_FP16
TEST_CASE("benchmark testing avgpool half&cudnn ") {
  for (int kk = 0; kk < kernel_shape.size(); kk++) {
    for (int ii = 0; ii < input_shape.size(); ii++) {
      auto i_shape = input_shape[ii];
      auto k_shape = kernel_shape[kk];
      auto s_shape = stride_shape[kk];
      xhcl::dims o_shape =
          xhcl::cnn::avg_pool2d::getOutputTensor(i_shape, s_shape, k_shape);
      int i_size = 1, k_size = 1, s_size = 1, o_size = 1;

      for (int i = 0; i < i_shape.size(); i++) {
        i_size *= i_shape[i];
        k_size *= k_shape[i];
        s_size *= s_shape[i];
        o_size *= o_shape[i];
      }

      SUBCASE(
          ("test_size is :" + std::to_string(i_size * 2 / 1024 / 1024) + "MB")
              .c_str()) {
        ankerl::nanobench::Bench b;
        ankerl::nanobench::Rng rng;
        b.title("avgpool size :" + std::to_string(i_size * 2 / 1024 / 1024) +
                " MB")
            .unit("half")
            .warmup(warmup)
            .epochs(epochs)
            .relative(true)
            .epochIterations(200);
        b.performanceCounters(true);

        xhcl::handle handle;
        std::vector<half> input(i_size, 0.0f);
        std::vector<half> output(o_size, 0.0f);
        cpu_base::random_vector(input, 1000, 1);
        auto i_tensor =
            xhcl::tensor(handle, input.data(), i_shape, xhcl::type::FP16,
                            xhcl::format_tag::NCHW);

        auto o_tensor =
            xhcl::tensor(handle, output.data(), o_shape, xhcl::type::FP16,
                            xhcl::format_tag::NCHW);

        xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d,
                                         i_tensor, o_tensor, k_shape, s_shape);
        // half alpha = 1.0;
        // half beta = 0;
#ifdef CUDNN_BENCHMARK
        cudnnHandle_t cudnn_handle;
        int padding_x = 0;
        int padding_y = 0;
        CUDNN_CALL(cudnnCreate(&cudnn_handle));
        // Create tensor descriptors
        cudnnTensorDescriptor_t input_descriptor, output_descriptor;

        CUDNN_CALL(cudnnCreateTensorDescriptor(&input_descriptor));
        // Set tensor descriptor for input
        CUDNN_CALL(cudnnSetTensor4dDescriptor(
            input_descriptor, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, i_shape[0],
            i_shape[1], i_shape[2], i_shape[3]));

        half *d_input, *d_output;
        CUDA_CALL(cudaMalloc(&d_input, i_size * sizeof(half)));
        CUDA_CALL(cudaMalloc(&d_output, o_size * sizeof(half)));
        CUDA_CALL(cudaMemcpy(d_input, input.data(), i_size * sizeof(half),
                             cudaMemcpyHostToDevice));

        // Calculate output dimensions

        // Set tensor descriptor for output
        CUDNN_CALL(cudnnCreateTensorDescriptor(&output_descriptor));
        CUDNN_CALL(cudnnSetTensor4dDescriptor(
            output_descriptor, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, o_shape[0],
            o_shape[1], o_shape[2], o_shape[3]));

        // Set pooling descriptor for average pooling
        cudnnPoolingDescriptor_t pooling_descriptor;
        cudnnCreatePoolingDescriptor(&pooling_descriptor);
        cudnnSetPooling2dDescriptor(
            pooling_descriptor, CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
            CUDNN_PROPAGATE_NAN, k_shape[2], k_shape[3], padding_y, padding_x,
            s_shape[2], s_shape[3]);

        // Perform pooling
        float alpha = 1.0f;
        float beta = 0.0f;

        // 创建和设置输入和输出张量描述符
        // int cnt_cudnn = 0;
        b.run("avgpool_cudnn_gpu_fp32", [&]() {
          cudnnPoolingForward(cudnn_handle, pooling_descriptor, &alpha,
                              input_descriptor, d_input, &beta,
                              output_descriptor, d_output);
        });
        // Cleanup
        cudnnDestroyPoolingDescriptor(pooling_descriptor);
        CUDA_CALL(cudaMemcpy(output.data(), d_output, o_size * sizeof(half),
                             cudaMemcpyDeviceToHost));

        CUDNN_CALL(cudnnDestroyTensorDescriptor(input_descriptor));
        CUDNN_CALL(cudnnDestroyTensorDescriptor(output_descriptor));
        CUDNN_CALL(cudnnDestroy(cudnn_handle));
        CUDA_CALL(cudaFree(d_input));
#else
        //   b.run("addmm_cudnn_sycl_fp32",
        //         [&]() { cpu_base::add(input0, input1, compare_output); });
#endif
        b.run("avgpool_cudnn_sycl_fp32", [&]() {
          // cnt++;
          avgpool.run();
        });
        handle.sync();

        handle.destroy();
      }
    }
  }
}
#endif

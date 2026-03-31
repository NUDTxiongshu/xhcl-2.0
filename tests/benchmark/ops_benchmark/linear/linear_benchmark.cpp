#include "benchmark_common.hpp"

// #define BENCHMARK_FP32_TEST
#define BENCHMARK_FP16_TEST

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#ifdef BENCHMARK_FP32_TEST
TEST_CASE("testing linear") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size * size * 4 / 1024 / 1024) +
             "MB")
                .c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("linear size :" + std::to_string(size * size * 4 / 1024 / 1024) +
              "MB")
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      std::vector<float> bias;
      int output_size = 2 * size;
      while (input.size() < size) {
        input.push_back(rng());
      }
      while (bias.size() < output_size) {
        bias.push_back(rng());
      }
      std::vector<float> weight;
      while (weight.size() < size * output_size) {
        weight.push_back(rng());
      }
      std::vector<float> output(output_size, 0.0f);
      std::vector<float> compare_output(output_size, 0.0f);
      // auto input_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);
      // auto output_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);
      // auto weight_desc =
      //     xhcl::buffer::desc({1, size, size, 1}, xhcl::type::FP32,
      //                           xhcl::format_tag::DEFAULT);
      // auto bias_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);

      auto i_tensor =
          xhcl::tensor(handle, input.data(), {1, size, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, output_size, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto w_tensor =
          xhcl::tensor(handle, weight.data(), {1, size, output_size, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);
      auto b_tensor =
          xhcl::tensor(handle, bias.data(), {1, output_size, 1, 1},
                          xhcl::type::FP32, xhcl::format_tag::NCHW);

      xhcl::ops::linear linear(handle, xhcl::op_t::forward, i_tensor,
                                  o_tensor, w_tensor, b_tensor);

#ifdef CUDNN_BENCHMARK
      int inputSize = size;
      int outputSize = output_size;
      cudnnHandle_t cudnnHandle;
      cublasHandle_t cublasHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));
      (cublasCreate(&cublasHandle));

      // 创建张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc, biasDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&biasDesc));
      auto cudnn_data_type = CUDNN_DATA_FLOAT;
      auto cuda_data_type = CUDA_R_32F;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          inputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, inputSize, 1, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          outputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, outputSize, 1, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          biasDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, outputSize, 1, 1));

      // 分配 GPU 内存
      float *d_input = NULL, *d_output = NULL, *d_weight = NULL, *d_bias = NULL;
      CUDA_CALL(cudaMalloc(&d_input, sizeof(float) * inputSize));
      CUDA_CALL(cudaMalloc(&d_output, sizeof(float) * outputSize));
      CUDA_CALL(cudaMalloc(&d_weight, sizeof(float) * inputSize * outputSize));
      CUDA_CALL(cudaMalloc(&d_bias, sizeof(float) * outputSize));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(float) * inputSize,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_weight, weight.data(),
                           sizeof(float) * inputSize * outputSize,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_bias, bias.data(), sizeof(float) * outputSize,
                           cudaMemcpyHostToDevice));
      const float alpha = 1.0f, beta = 0.0f;
      b.run("linear_cuda_gpu_fp32", [=]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, outputSize, 1,
                      inputSize, &alpha, d_weight, cuda_data_type, outputSize,
                      d_input, cuda_data_type, inputSize, &beta, d_output,
                      cuda_data_type, outputSize);
        cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                       outputDesc, d_output);
      });
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(d_weight));
      CUDA_CALL(cudaFree(d_bias));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(biasDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      (cublasDestroy(cublasHandle));
#endif
#ifdef CPU_BENCHMARK
      b.run("linear_cpu_fp32",
            [&]() { cpu_base::linear(input, compare_output, weight, bias); });
#endif
      b.run("linear_sycl_fp32", [&]() { linear.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef BENCHMARK_FP16_TEST
TEST_CASE("testing linear") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("linear size :" + std::to_string(size*size*2*2/1024/1024) + "MB")
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true);
      b.performanceCounters(true);

      xhcl::handle handle;
      int output_size = 2*size;
      std::vector<half> input(size);
      std::vector<half> bias(output_size);
      std::vector<half> weight(size * output_size);
      cpu_base::random_vector(input, 100);
      cpu_base::random_vector(bias, 1);
      cpu_base::random_vector(weight, 100);
      std::vector<float> output(output_size, 0.0f);
      std::vector<float> compare_output(output_size, 0.0f);
      // auto input_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);
      // auto output_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);
      // auto weight_desc =
      //     xhcl::buffer::desc({1, size, size, 1}, xhcl::type::FP32,
      //                           xhcl::format_tag::DEFAULT);
      // auto bias_desc = xhcl::buffer::desc(
      //     {1, size, 1, 1}, xhcl::type::FP32,
      //     xhcl::format_tag::DEFAULT);

      auto i_tensor =
          xhcl::tensor(handle, input.data(), {1, size, 1, 1},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {1, output_size, 1, 1},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto w_tensor =
          xhcl::tensor(handle, weight.data(), {1, size, output_size, 1},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);
      auto b_tensor =
          xhcl::tensor(handle, bias.data(), {1, output_size, 1, 1},
                          xhcl::type::FP16, xhcl::format_tag::NCHW);

      xhcl::ops::linear linear(handle, xhcl::op_t::forward, i_tensor,
                                  o_tensor, w_tensor, b_tensor);

#ifdef CUDNN_BENCHMARK
      int inputSize = size;
      int outputSize = output_size;
      cudnnHandle_t cudnnHandle;
      cublasHandle_t cublasHandle;
      CUDNN_CALL(cudnnCreate(&cudnnHandle));
      (cublasCreate(&cublasHandle));

      // 创建张量描述符
      cudnnTensorDescriptor_t inputDesc, outputDesc, biasDesc;
      CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
      CUDNN_CALL(cudnnCreateTensorDescriptor(&biasDesc));
      auto cudnn_data_type = CUDNN_DATA_HALF;
      auto cuda_data_type = CUDA_R_16F;

      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          inputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, inputSize, 1, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          outputDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, outputSize, 1, 1));
      CUDNN_CALL(cudnnSetTensor4dDescriptor(
          biasDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, outputSize, 1, 1));

      // 分配 GPU 内存
      half *d_input = NULL, *d_output = NULL, *d_weight = NULL, *d_bias = NULL;
      CUDA_CALL(cudaMalloc(&d_input, sizeof(half) * inputSize));
      CUDA_CALL(cudaMalloc(&d_output, sizeof(half) * outputSize));
      CUDA_CALL(cudaMalloc(&d_weight, sizeof(half) * inputSize * outputSize));
      CUDA_CALL(cudaMalloc(&d_bias, sizeof(half) * outputSize));

      CUDA_CALL(cudaMemcpy(d_input, input.data(), sizeof(half) * inputSize,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_weight, weight.data(),
                           sizeof(half) * inputSize * outputSize,
                           cudaMemcpyHostToDevice));
      CUDA_CALL(cudaMemcpy(d_bias, bias.data(), sizeof(half) * outputSize,
                           cudaMemcpyHostToDevice));
      const float alpha = 1.0f, beta = 0.0f;
      b.run("linear_cuda_gpu_fp32", [=]() {
        cublasSgemmEx(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, outputSize, 1,
                      inputSize, &alpha, d_weight, cuda_data_type, outputSize,
                      d_input, cuda_data_type, inputSize, &beta, d_output,
                      cuda_data_type, outputSize);
        cudnnAddTensor(cudnnHandle, &alpha, biasDesc, d_bias, &alpha,
                       outputDesc, d_output);
      });
      CUDA_CALL(cudaFree(d_input));
      CUDA_CALL(cudaFree(d_output));
      CUDA_CALL(cudaFree(d_weight));
      CUDA_CALL(cudaFree(d_bias));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
      CUDNN_CALL(cudnnDestroyTensorDescriptor(biasDesc));
      CUDNN_CALL(cudnnDestroy(cudnnHandle));
      (cublasDestroy(cublasHandle));
#endif
#ifdef CPU_BENCHMARK
      b.run("linear_cpu_fp32",
            [&]() { cpu_base::linear(input, compare_output, weight, bias); });
#endif
      b.run("linear_sycl_fp32", [&]() { linear.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

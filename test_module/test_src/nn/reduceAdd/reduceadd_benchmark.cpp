#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"
#include <cublas_v2.h>

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast reduceadd fp32") {
  int64_t size = 25300;

  std::string test_info;

  test_info = "[Fast|CHANNEL|NCHW]";
  std::string per_dims_size = "[" + std::to_string(size) + "]";

  std::vector<float> input(size, 1.0f);
  test_base::random_vector(input);

  std::vector<float> output(1, 0.0f);
  std::vector<float> compare_output(1, 0.0f);

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  cudnn_format = CUDNN_TENSOR_NCHW;

  cudnnDataType_t cudnn_datatype;
  cudnn_datatype = CUDNN_DATA_FLOAT;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_datatype, 1, 1, 1, size));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_datatype, 1, 1, 1, 1));

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, 1 * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_input, size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(float),
                       cudaMemcpyHostToDevice));

  // 归约描述符
  cudnnReduceTensorDescriptor_t reduceDesc;
  CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduceDesc));
  CUDNN_CALL(cudnnSetReduceTensorDescriptor(
      reduceDesc, CUDNN_REDUCE_TENSOR_ADD, cudnn_datatype,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
      CUDNN_32BIT_INDICES));

  void* workspace = nullptr;
  size_t workspaceSize = 0;
  CUDNN_CALL(cudnnGetReductionWorkspaceSize(cudnnHandle, reduceDesc, inputDesc,
                                            outputDesc, &workspaceSize));
  CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

  const float alpha = 1.0f;  // 用于计算平均值
  const float beta = 0.0f;

  CUDNN_CALL(cudnnReduceTensor(cudnnHandle, reduceDesc, nullptr, 0, workspace,
                               workspaceSize, &alpha, inputDesc, d_input, &beta,
                               outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       1 * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::NCHW;

  auto input_tensor = xhcl::tensor(handle, input.data(), {1, 1, 1, size},
                                      xhcl ::type::FP32, format);
  auto output_tensor = xhcl::tensor(handle, output.data(), {1, 1, 1, 1},
                                       xhcl ::type::FP32, format);

  xhcl::ops::reduce_add reduceadd(handle, xhcl::op_t::forward,
                                    input_tensor, output_tensor);

  reduceadd.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-4));

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

#ifdef BENCHMARK
  ankerl::nanobench::Bench b;
  b.title(test_info + per_dims_size)
      .unit("float")
      .warmup(warmup)
      .epochs(epochs)
      .relative(true)
      .epochIterations(200);
  b.performanceCounters(true);

#ifdef CUDNN
  b.run("reduceadd_cudnn_fp32", [&]() {
    CUDNN_CALL(cudnnReduceTensor(cudnnHandle, reduceDesc, nullptr, 0, workspace,
                               workspaceSize, &alpha, inputDesc, d_input, &beta,
                               outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(workspace));
  CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduceDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

  b.run("reduceadd_sycl_fp32", [&]() {
    reduceadd.run();
    handle.sync();
  });
#endif
}

TEST_CASE("testing fast reduceadd fp16") {
  int64_t size = 25300;

  std::string test_info;

  test_info = "[Fast|CHANNEL|NCHW]";
  std::string per_dims_size = "[" + std::to_string(size) + "]";

  std::vector<half> input(size, 1.0f);
  test_base::random_vector(input);

  std::vector<half> output(1, 0.0f);
  std::vector<half> compare_output(1, 0.0f);

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  cudnn_format = CUDNN_TENSOR_NCHW;

  cudnnDataType_t cudnn_datatype;
  cudnn_datatype = CUDNN_DATA_HALF;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_datatype, 1, 1, 1, size));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, CUDNN_TENSOR_NCHW,
                                        cudnn_datatype, 1, 1, 1, 1));

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, 1 * sizeof(half)));
  CUDA_CALL(cudaMalloc(&d_input, size * sizeof(half)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), size * sizeof(half),
                       cudaMemcpyHostToDevice));

  // 归约描述符
  cudnnReduceTensorDescriptor_t reduceDesc;
  CUDNN_CALL(cudnnCreateReduceTensorDescriptor(&reduceDesc));
  CUDNN_CALL(cudnnSetReduceTensorDescriptor(
      reduceDesc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT,
      CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES,
      CUDNN_32BIT_INDICES));

  void* workspace = nullptr;
  size_t workspaceSize = 0;
  CUDNN_CALL(cudnnGetReductionWorkspaceSize(cudnnHandle, reduceDesc, inputDesc,
                                            outputDesc, &workspaceSize));
  CUDA_CALL(cudaMalloc(&workspace, workspaceSize));

  const float alpha = 1.0f;  // 用于计算平均值
  const float beta = 0.0f;

  CUDNN_CALL(cudnnReduceTensor(cudnnHandle, reduceDesc, nullptr, 0, workspace,
                               workspaceSize, &alpha, inputDesc, d_input, &beta,
                               outputDesc, d_output));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       1 * sizeof(half), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;
  xhcl::format_tag format = xhcl::format_tag::NCHW;

  auto input_tensor = xhcl::tensor(handle, input.data(), {1, 1, 1, size},
                                      xhcl ::type::FP16, format);
  auto output_tensor = xhcl::tensor(handle, output.data(), {1, 1, 1, 1},
                                       xhcl ::type::FP16, format);

  xhcl::ops::reduce_add reduceadd(handle, xhcl::op_t::forward,
                                    input_tensor, output_tensor);

  reduceadd.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<half>(compare_output, output, 1E-4));

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

#ifdef BENCHMARK
  ankerl::nanobench::Bench b;
  b.title(test_info + per_dims_size)
      .unit("half")
      .warmup(warmup)
      .epochs(epochs)
      .relative(true)
      .epochIterations(200);
  b.performanceCounters(true);

#ifdef CUDNN
  b.run("reduceadd_cudnn_fp16", [&]() {
    CUDNN_CALL(cudnnReduceTensor(cudnnHandle, reduceDesc, nullptr, 0, workspace,
                               workspaceSize, &alpha, inputDesc, d_input, &beta,
                               outputDesc, d_output));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
  CUDA_CALL(cudaFree(workspace));
  CUDNN_CALL(cudnnDestroyReduceTensorDescriptor(reduceDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroy(cudnnHandle));
#endif

#ifdef HIP
/*TODO*/
#endif

#ifdef VENDOR1
/*TODO*/
#endif

#ifdef VENDOR2
/*TODO*/
#endif

#ifdef VENDOR3
/*TODO*/
#endif

  b.run("reduceadd_sycl_fp16", [&]() {
    reduceadd.run();
    handle.sync();
  });
#endif
}

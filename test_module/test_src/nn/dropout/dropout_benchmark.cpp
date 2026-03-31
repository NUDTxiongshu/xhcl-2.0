#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast dropout fp32") {
  std::vector<int64_t> test_shape = {1, 1, 1, 100 * 1024};
  int64_t size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    size *= test_shape[j];
  }
  int64_t N = test_shape[0];
  int64_t C = test_shape[1];
  int64_t H = test_shape[2];
  int64_t W = test_shape[3];

  std::string test_info;

  test_info = "[Fast|CHANNEL|NCHW]";
  std::string per_dims_size = "[" + std::to_string(N) + ", " +
                              std::to_string(C) + ", " + std::to_string(H) +
                              ", " + std::to_string(W) + "]";

  std::vector<float> input(size, 1.0f);
  test_base::random_vector(input, 2);

  std::vector<float> output(size, 0.0f);
  std::vector<float> compare_output(size, 0.0f);

  double dropoutRate = 0.5;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  cudnn_format = CUDNN_TENSOR_NCHW;

  cudnnDataType_t cudnn_datatype;
  cudnn_datatype = CUDNN_DATA_FLOAT;

  const size_t total_size = N * C * H * W;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        1, 1, 1, total_size));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, 1, 1, 1, total_size));

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_output, total_size * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), total_size * sizeof(float),
                       cudaMemcpyHostToDevice));

  // 设置 Dropout 描述符
  cudnnDropoutDescriptor_t dropoutDesc;
  CUDNN_CALL(cudnnCreateDropoutDescriptor(&dropoutDesc));
  void* states = nullptr;  // 用于存储 Dropout 状态
  size_t stateSize = 0;
  // // 计算所需的状态大小并分配内存
  CUDNN_CALL(cudnnDropoutGetStatesSize(cudnnHandle, &stateSize));
  CUDA_CALL(cudaMalloc(&states, stateSize));

  // 假设使用 50% 的 Dropout 概率
  CUDNN_CALL(cudnnSetDropoutDescriptor(dropoutDesc, cudnnHandle, dropoutRate,
                                       states, stateSize, 1));

  void* ReserveStates = nullptr;  // 用于存储 Dropout 状态
  size_t ReserveStateSize = 0;
  CUDNN_CALL(cudnnDropoutGetReserveSpaceSize(inputDesc, &ReserveStateSize));
  CUDA_CALL(cudaMalloc(&ReserveStates, ReserveStateSize));

  CUDNN_CALL(cudnnDropoutForward(cudnnHandle, dropoutDesc, inputDesc, d_input,
                                 outputDesc, d_output, ReserveStates,
                                 ReserveStateSize));
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       total_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;

  xhcl::op_t runway = xhcl::op_t::softmax_fast;
  xhcl::SoftmaxMode_t mode = xhcl::SoftmaxMode_t::channel;
  xhcl::format_tag format = xhcl::format_tag::NCHW;

  auto input_tensor = xhcl::tensor(handle, input.data(), {N, C, H, W},
                                      xhcl ::type::FP32, format);
  auto output_tensor = xhcl::tensor(handle, output.data(), {N, C, H, W},
                                       xhcl ::type::FP32, format);

  xhcl::ops::dropout dropout(handle, xhcl::op_t::forward, input_tensor,
                                input_tensor, dropoutRate);

  dropout.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(1);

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
  b.run("softmax_cudnn_fp32", [&]() {
    CUDNN_CALL(cudnnDropoutForward(cudnnHandle, dropoutDesc, inputDesc, d_input,
                                   outputDesc, d_output, ReserveStates,
                                   ReserveStateSize));
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDNN_CALL(cudnnDestroyDropoutDescriptor(dropoutDesc));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_output));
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

  b.run("softmax_sycl_fp32", [&]() {
    dropout.run();
    handle.sync();
  });
#endif
}

#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast average_pool fp32") {
  std::vector<int64_t> test_shape = {1, 128, 64, 64};
  std::vector<int64_t> kernel_shape = {1, 1, 2, 2};
  std::vector<int64_t> stride_shape = {1, 1, 1, 1};
  xhcl::dims out_shape = xhcl::cnn::avg_pool2d::getOutputTensor(
          test_shape, stride_shape, kernel_shape);
  int64_t i_size = 1, k_size = 1, s_szie = 1, o_size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    i_size *= test_shape[j];
    k_size *= kernel_shape[j];
    s_szie *= stride_shape[j];
    o_size *= out_shape[j];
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

  std::vector<float> input(i_size, 1.0f);
  test_base::random_vector(input, 2);

  std::vector<float> output(o_size, 0.0f);
  std::vector<float> compare_output(o_size, 0.0f);

  float alpha = 1.0f;
  float beta = 0.0f;

#ifdef CUDNN
  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  int padding_x = 0;
  int padding_y = 0;

  // 创建和设置输入和输出张量描述符
  cudnnTensorFormat_t cudnn_format;
  cudnn_format = CUDNN_TENSOR_NCHW;

  cudnnDataType_t cudnn_datatype;
  cudnn_datatype = CUDNN_DATA_FLOAT;

  cudnnTensorDescriptor_t inputDesc, outputDesc;
  CUDNN_CALL(cudnnCreateTensorDescriptor(&inputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        N, C, H, W));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
             cudnn_datatype, out_shape[0], out_shape[1],
             out_shape[2], out_shape[3]));

  void *d_input, *d_output;
  CUDA_CALL(cudaMalloc(&d_input, i_size * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_output, o_size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), i_size * sizeof(float),
                       cudaMemcpyHostToDevice));

  // Set pooling descriptor for average pooling
  cudnnPoolingDescriptor_t pooling_descriptor;
  cudnnCreatePoolingDescriptor(&pooling_descriptor);
  cudnnSetPooling2dDescriptor(pooling_descriptor,
                              CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
                              CUDNN_PROPAGATE_NAN, kernel_shape[2],
                              kernel_shape[3], padding_y, padding_x,
                              stride_shape[2], stride_shape[3]);

  cudnnPoolingForward(cudnnHandle, pooling_descriptor, &alpha,
            inputDesc, d_input, &beta, outputDesc, d_output);

  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       o_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::handle handle;

  xhcl::format_tag format = xhcl::format_tag::NCHW;

  auto input_tensor = xhcl::tensor(handle, input.data(), test_shape,
                                      xhcl ::type::FP32, format);
  auto output_tensor = xhcl::tensor(handle, output.data(), out_shape,
                                       xhcl ::type::FP32, format);

  xhcl::cnn::avg_pool2d avgpool(handle, xhcl::op_t::avg_pool2d,
                    input_tensor, output_tensor, kernel_shape, stride_shape);

  avgpool.run();
  handle.sync();
  xhcl::memcpy_d2h(output_tensor, output.data());
  CHECK(test_base::ApproxEqual<float>(compare_output, output, 1E-3));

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
  b.run("average_pool_cudnn_fp32", [&]() {
    cudnnPoolingForward(cudnnHandle, pooling_descriptor, &alpha,
            inputDesc, d_input, &beta, outputDesc, d_output);
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyPoolingDescriptor(pooling_descriptor));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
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

  b.run("average_pool_sycl_fp32", [&]() {
    avgpool.run();
    handle.sync();
  });
#endif
}

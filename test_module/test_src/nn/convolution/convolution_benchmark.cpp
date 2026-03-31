#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing fast convolution fp32") {
  std::vector<int64_t> test_shape = {1, 64, 256, 256};
  int64_t size = 1;
  for (int j = 0; j < test_shape.size(); j++) {
    size *= test_shape[j];
  }
  int64_t N = test_shape[0];
  int64_t C = test_shape[1];
  int64_t H = test_shape[2];
  int64_t W = test_shape[3];
  int64_t Cout = 3;
  int64_t Hk = 3;
  int64_t Wk = Hk;

  std::string test_info;

  test_info = "[Fast|CHANNEL|NCHW]";
  std::string per_dims_size = "[" + std::to_string(N) + ", " +
                              std::to_string(C) + ", " + std::to_string(H) +
                              ", " + std::to_string(W) + "]";

  std::vector<float> input(size, 1.0f);
  test_base::random_vector(input, 2);

  int64_t filter_size = Cout * C * 3 * 3;
  std::vector<float> filter(filter_size, 1.0f);
  test_base::random_vector(input, 2);

  xhcl::handle handle;
  auto input_ts =
      xhcl::tensor(handle, input.data(), {N, C, H, W}, xhcl::type::FP32,
                      xhcl::format_tag::NCHW);
  auto filter_ts =
      xhcl::tensor(handle, filter.data(), {Cout, C, Hk, Wk},
                      xhcl::type::FP32, xhcl::format_tag::NCHW);

  auto conv_params = xhcl::cnn::conv_params_calc(input_ts, filter_ts);

  float alpha = 1.0f;
  float beta = 0.0f;

  int Hout = conv_params.out_h;
  int Wout = conv_params.out_w;
  int Hstride = conv_params.h_stride;
  int Wstride = conv_params.w_stride;
  int Hpad = conv_params.h_pad;
  int Wpad = conv_params.w_pad;

  int out_size = N * Cout * Hout * Wout;

  std::vector<float> output(out_size, 0.0f);
  std::vector<float> compare_output(out_size, 0.0f);

  auto output_ts =
      xhcl::tensor(handle, output.data(), {N, Cout, Hout, Wout},
                      xhcl::type::FP32, xhcl::format_tag::NCHW);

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
  CUDNN_CALL(cudnnSetTensor4dDescriptor(inputDesc, cudnn_format, cudnn_datatype,
                                        N, C, H, W));

  CUDNN_CALL(cudnnCreateTensorDescriptor(&outputDesc));
  CUDNN_CALL(cudnnSetTensor4dDescriptor(outputDesc, cudnn_format,
                                        cudnn_datatype, N, Cout, Hout, Wout));

  cudnnFilterDescriptor_t filterDesc;
  CUDNN_CALL(cudnnCreateFilterDescriptor(&filterDesc));
  CUDNN_CALL(cudnnSetFilter4dDescriptor(filterDesc, cudnn_datatype,
                                        cudnn_format, Cout, C, Hk, Wk));

  cudnnConvolutionDescriptor_t convDesc;
  CUDNN_CALL(cudnnCreateConvolutionDescriptor(&convDesc));
  CUDNN_CALL(cudnnSetConvolution2dDescriptor(
      convDesc, Hpad, Wpad, Hstride, Wstride, 1, 1, CUDNN_CROSS_CORRELATION,
      cudnn_datatype));

  cudnnMathType_t mathType = CUDNN_FMA_MATH;
  CUDNN_CALL(cudnnSetConvolutionMathType(convDesc, mathType))

  cudnnConvolutionFwdAlgo_t convAlgo = (cudnnConvolutionFwdAlgo_t)0;

  int work_size;
  CUDNN_CALL(cudnnGetConvolutionForwardWorkspaceSize(
      cudnnHandle, inputDesc, filterDesc, convDesc, outputDesc, convAlgo,
      reinterpret_cast<size_t *>(&work_size)));

  float *extra;
  CUDA_CALL(cudaMalloc(reinterpret_cast<void **>(&extra), work_size));

  void *d_input, *d_filter, *d_output;
  const size_t total_size = N * C * H * W;
  CUDA_CALL(cudaMalloc(&d_output, out_size * sizeof(float)));
  CUDA_CALL(cudaMalloc(&d_input, total_size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_input, input.data(), total_size * sizeof(float),
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMalloc(&d_filter, filter_size * sizeof(float)));
  CUDA_CALL(cudaMemcpy(d_filter, filter.data(), filter_size * sizeof(float),
                       cudaMemcpyHostToDevice));

  cudnnConvolutionForward(cudnnHandle, &alpha, inputDesc, d_input, filterDesc,
                          d_filter, convDesc, convAlgo, extra, work_size, &beta,
                          outputDesc, d_output);
  cudaDeviceSynchronize();

  CUDA_CALL(cudaMemcpy(compare_output.data(), d_output,
                       out_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

  xhcl::cnn::convolution implicit_gemm(
      handle, input_ts, filter_ts, output_ts, xhcl::op_t::implicit_gemm,
      conv_params);

  implicit_gemm.run();
  handle.sync();
  xhcl::memcpy_d2h(output_ts, output.data());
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
  b.run("convolution_cudnn_fp32", [&]() {
    cudnnConvolutionForward(cudnnHandle, &alpha, inputDesc, d_input, filterDesc,
                            d_filter, convDesc, convAlgo, extra, work_size,
                            &beta, outputDesc, d_output);
    cudaDeviceSynchronize();
  });

  // 清理资源
  CUDNN_CALL(cudnnDestroyTensorDescriptor(inputDesc));
  CUDNN_CALL(cudnnDestroyFilterDescriptor(filterDesc));
  CUDNN_CALL(cudnnDestroyTensorDescriptor(outputDesc));
  CUDA_CALL(cudaFree(d_input));
  CUDA_CALL(cudaFree(d_filter));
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

  b.run("convolution_sycl_fp32", [&]() {
    implicit_gemm.run();
    handle.sync();
  });
#endif
}

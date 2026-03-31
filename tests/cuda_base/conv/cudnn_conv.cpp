#include "cuda_base.hpp"

namespace cuda_base {

template void conv_test(float* in, float* kernel, float* out,
                        xhcl::cnn::conv_params& params, bool is_int);
template void conv_test(half* in, half* kernel, half* out,
                        xhcl::cnn::conv_params& params, bool is_int);
template void conv_test(int8_t* in, int8_t* kernel, int8_t* out,
                        xhcl::cnn::conv_params& params, bool is_int);

template <typename T>
void conv_test(T* in, T* kernel, T* out, xhcl::cnn::conv_params& params,
               bool is_int) {
  int N = params.n;
  int inC = params.c_in;
  int inH = params.in_h;
  int inW = params.in_w;
  int outC = params.c_out;
  int outH = params.out_h;
  int outW = params.out_w;
  int kernelH = params.k_h;
  int kernelW = params.k_w;
  int pad_h = params.h_pad;
  int pad_w = params.w_pad;
  int stride_h = params.h_stride;
  int stride_w = params.w_stride;

  int bpe = 4;

  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (!is_int && sizeof(T) == 2) {
    cudnn_data_type = CUDNN_DATA_HALF;
    bpe = 2;
  } else if (sizeof(T) == 1) {
    cudnn_data_type = CUDNN_DATA_INT8;
    bpe = 1;
  }

  cudnnHandle_t cudnnHandle;
  CUDNN_CALL(cudnnCreate(&cudnnHandle));
  cudnnHandle_t handle;
  cudnnCreate(&handle);
  cudnnTensorDescriptor_t input_desc;
  cudnnCreateTensorDescriptor(&input_desc);
  cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW, cudnn_data_type, N,
                             inC, inH, inW);

  cudnnTensorDescriptor_t output_desc;
  cudnnCreateTensorDescriptor(&output_desc);
  cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, cudnn_data_type, N,
                             outC, outH, outW);

  cudnnFilterDescriptor_t kernel_desc;
  cudnnCreateFilterDescriptor(&kernel_desc);
  cudnnSetFilter4dDescriptor(kernel_desc, cudnn_data_type, CUDNN_TENSOR_NCHW,
                             outC, inC, kernelH,
                             kernelW);  // k-outputChannel c-inputChannel h w

  // 卷积描述符
  cudnnConvolutionDescriptor_t conv_desc;
  cudnnCreateConvolutionDescriptor(&conv_desc);
  // pad_h-padding height pad_w u-vertical filter stride v-horizontal filter
  // stride
  cudnnSetConvolution2dDescriptor(conv_desc, pad_h, pad_w, stride_h, stride_w,
                                  1, 1, CUDNN_CONVOLUTION, CUDNN_DATA_FLOAT);
  // 运算空间
  size_t space_size = 0;
  cudnnConvolutionFwdAlgo_t alg_kind = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  cudnnStatus_t Error = cudnnGetConvolutionForwardWorkspaceSize(
      handle, input_desc, kernel_desc, conv_desc, output_desc, alg_kind,
      &space_size);

  void* workspace = nullptr;
  cudaMalloc(&workspace, space_size);

  // 初始化GPU数据
  auto alpha = 1.0f;
  auto beta = 0.0f;
  size_t input_size = N * inC * inH * inW * bpe;
  size_t kernel_size = outC * inC * kernelH * kernelW * bpe;
  size_t output_size = N * outC * outH * outW * bpe;

  void* dev_input = nullptr;
  cudaMalloc(&dev_input, input_size);
  cudaMemcpy(dev_input, in, input_size, cudaMemcpyHostToDevice);
  void* dev_kernel = nullptr;
  cudaMalloc(&dev_kernel, kernel_size);
  cudaMemcpy(dev_kernel, kernel, kernel_size, cudaMemcpyHostToDevice);
  void* dev_output = nullptr;
  cudaMalloc(&dev_output, output_size);

  Error = cudnnConvolutionForward(
      handle, &alpha, input_desc, dev_input, kernel_desc, dev_kernel, conv_desc,
      alg_kind, workspace, space_size, &beta, output_desc, dev_output);

  cudaMemcpy(out, dev_output, output_size, cudaMemcpyDeviceToHost);

  cudaFree(workspace);
  cudnnDestroyTensorDescriptor(input_desc);
  cudnnDestroyTensorDescriptor(output_desc);
  cudnnDestroyFilterDescriptor(kernel_desc);
  cudnnDestroyConvolutionDescriptor(conv_desc);
  cudnnDestroy(handle);
}

}  // namespace cuda_base

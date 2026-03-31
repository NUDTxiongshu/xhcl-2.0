#ifndef __CUDA_IMPLICIT_GEMM_IMPL_CPP__
#define __CUDA_IMPLICIT_GEMM_IMPL_CPP__

#include "cuda_conv_impl.hpp"

namespace xhcl {
namespace cnn {

// CUDA is the second choice;

void implicit_gemm_cuda::impl(xhcl::handle &handle,
                                     xhcl::tensor &input,
                                     xhcl::tensor &filter,
                                     xhcl::tensor &output,
                                     xhcl::cnn::conv_params &params,
                                     void *alpha, void *beta) {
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

  auto itype = input.t_desc->type;
  auto cudnn_data_type = CUDNN_DATA_FLOAT;
  if (itype == xhcl::type::FP16) {
    cudnn_data_type = CUDNN_DATA_HALF;
    bpe = 2;
  } else if (itype == xhcl::type::INT8) {
    cudnn_data_type = CUDNN_DATA_INT8;
    bpe = 1;
  }

  auto cudnn =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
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
      *cudnn, input_desc, kernel_desc, conv_desc, output_desc, alg_kind,
      &space_size);

  void *workspace = nullptr;
  cudaMalloc(&workspace, space_size);

  // 初始化GPU数据
  auto alpha1 = 1.0f;
  auto beta1 = 0.0f;
  if (alpha != nullptr || beta != nullptr) {
    alpha1 = *static_cast<float *>(alpha);
    beta1 = *static_cast<float *>(beta);
  }
  size_t input_size = N * inC * inH * inW * bpe;
  size_t kernel_size = outC * inC * kernelH * kernelW * bpe;
  size_t output_size = N * outC * outH * outW * bpe;

  void *dev_input = (static_cast<tensor_data *>(input.ts_data)
                         ->getTensorPtr(handle, CUDA_BACKEND));
  void *dev_kernel = (static_cast<tensor_data *>(filter.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));
  void *dev_output = (static_cast<tensor_data *>(output.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));

  Error = cudnnConvolutionForward(*cudnn, &alpha1, input_desc, dev_input,
                                  kernel_desc, dev_kernel, conv_desc, alg_kind,
                                  workspace, space_size, &beta1, output_desc,
                                  dev_output);

  cudaFree(workspace);
  cudnnDestroyTensorDescriptor(input_desc);
  cudnnDestroyTensorDescriptor(output_desc);
  cudnnDestroyFilterDescriptor(kernel_desc);
  cudnnDestroyConvolutionDescriptor(conv_desc);
  //   delete input_desc;
  //   delete output_desc;
}

}  // namespace cnn
}  // namespace xhcl

#endif  // __CUDA_CONV_IMPL_CPP__

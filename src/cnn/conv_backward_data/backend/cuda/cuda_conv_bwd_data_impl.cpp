#ifndef __CUDA_CONV_BWD_DATA_IMPL_CPP__
#define __CUDA_CONV_BWD_DATA_IMPL_CPP__

#include "cuda_conv_backward_data_impl.hpp"

namespace xhcl {
namespace cnn {

void conv_bwd_data_cuda::impl(xhcl::handle &handle, xhcl::tensor &grad_output,
                            xhcl::tensor &filter, xhcl::tensor &grad_input,
                            xhcl::cnn::conv_params &params, void *alpha,
                            void *beta) {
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
  auto itype = grad_input.t_desc->type;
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
  
  // grad_output is dy (diff_dst)
  cudnnTensorDescriptor_t *dy_desc = cudnn_desc_create(grad_output);
  // grad_input is dx (diff_src)
  cudnnTensorDescriptor_t *dx_desc = cudnn_desc_create(grad_input);

  cudnnFilterDescriptor_t kernel_desc;
  cudnnCreateFilterDescriptor(&kernel_desc);
  cudnnTensorFormat_t filter_format = CUDNN_TENSOR_NCHW;
  if (filter.t_desc->ftag == xhcl::format_tag::NHWC) {
    filter_format = CUDNN_TENSOR_NHWC;
  }
  cudnnSetFilter4dDescriptor(kernel_desc, cudnn_data_type, filter_format,
                             outC, inC, kernelH,
                             kernelW);  

  cudnnConvolutionDescriptor_t conv_desc;
  cudnnCreateConvolutionDescriptor(&conv_desc);
  cudnnSetConvolution2dDescriptor(conv_desc, pad_h, pad_w, stride_h, stride_w,
                                  1, 1, CUDNN_CONVOLUTION, CUDNN_DATA_FLOAT);


    cudnnSetConvolutionMathType(conv_desc, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION);//tensor core开关
  
  
  size_t space_size = 0;
  cudnnConvolutionBwdDataAlgo_t alg_kind = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  
  cudnnStatus_t Error = cudnnGetConvolutionBackwardDataWorkspaceSize(
      *cudnn, kernel_desc, *dy_desc, conv_desc, *dx_desc, alg_kind,
      &space_size);

  void *workspace = nullptr;
  if (space_size > 0) {
      cudaMalloc(&workspace, space_size);
  }

  auto alpha1 = 1.0f;
  auto beta1 = 0.0f;
  if (alpha != nullptr || beta != nullptr) {
    alpha1 = *static_cast<float *>(alpha);
    beta1 = *static_cast<float *>(beta);
  }

  void *dev_dy = (static_cast<tensor_data *>(grad_output.ts_data)
                         ->getTensorPtr(handle, CUDA_BACKEND));
  void *dev_kernel = (static_cast<tensor_data *>(filter.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));
  void *dev_dx = (static_cast<tensor_data *>(grad_input.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));

  Error = cudnnConvolutionBackwardData(*cudnn, &alpha1, kernel_desc, dev_kernel,
                                  *dy_desc, dev_dy, conv_desc, alg_kind,
                                  workspace, space_size, &beta1, *dx_desc,
                                  dev_dx);

  if (workspace) cudaFree(workspace);
  cudnnDestroyTensorDescriptor(*dy_desc);
  cudnnDestroyTensorDescriptor(*dx_desc);
  cudnnDestroyFilterDescriptor(kernel_desc);
  cudnnDestroyConvolutionDescriptor(conv_desc);
  delete dy_desc;
  delete dx_desc;
}

}  // namespace cnn
}  // namespace xhcl

#endif

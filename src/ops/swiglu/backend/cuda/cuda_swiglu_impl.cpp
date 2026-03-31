#ifndef __CUDA_SWIGLU_IMPL_CPP__
#define __CUDA_SWIGLU_IMPL_CPP__

#include "cuda_swiglu_impl.hpp"

namespace xhcl {
namespace ops {

//---------------------- cuda_mean_buffer-------------------------------
void xhcl::ops::swiglu_cuda::impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                                    xhcl::tensor &weight_tensor, xhcl::tensor &bias_tensor,
                                    xhcl::tensor &output_tensor, float beta1) {
  DEBUG("ENTER\n");
  DEBUG("cuda swiglu use tensor!\n");
  auto data_type = input_tensor.t_desc->type;

  auto cudnn_handle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
  auto cublas_handle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  auto i_dims = input_tensor.t_desc->dims;
  auto weight_dims = weight_tensor.t_desc->dims;
  const int M = i_dims[2];
  const int K = i_dims[3];
  const int N = weight_dims[3] / 2;
  auto i_tmp = static_cast<tensor_data *>(input_tensor.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output_tensor.ts_data);
  auto weight_tmp = static_cast<tensor_data *>(weight_tensor.ts_data);
  auto bias_tmp = static_cast<tensor_data *>(bias_tensor.ts_data);
  
  float alpha = 1.0f;
  float beta = 0.0f;

  if (data_type == xhcl::type::FP32) {
    auto i_data = static_cast<float *>(i_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto weight_data = static_cast<float *>(weight_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto o_data = static_cast<float *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto bias_data = static_cast<float *>(bias_tmp->getTensorPtr(handle, CUDA_BACKEND));

    float* xw = nullptr;
    cudaMalloc(&xw, 3*M * N * sizeof(float));

    auto cudnn_data_type = CUDNN_DATA_FLOAT;
    auto cublas_data_type = CUDA_R_32F;

    float* xw_sigmoid = xw + M * N;
    float* xv = xw_sigmoid + M * N;      

    cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
              N, M, K,
              &alpha, 
              weight_data, cublas_data_type, 2*N,
              i_data, cublas_data_type, K,
              &beta,
              xw, cublas_data_type, N);

    cudnnTensorDescriptor_t biasDesc;
    cudnnCreateTensorDescriptor(&biasDesc);
    cudnnSetTensor4dDescriptor(biasDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, N, 1, 1);

    cudnnTensorDescriptor_t srcDesc;
    cudnnCreateTensorDescriptor(&srcDesc);
    cudnnSetTensor4dDescriptor(srcDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, M, N, 1, 1);

    cudnnAddTensor(*cudnn_handle, &alpha, biasDesc, bias_data, &alpha, srcDesc, xw);

    cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                  N, M, K,
                  &alpha,
                  weight_data+N, cublas_data_type, 2*N,
                  i_data, cublas_data_type, K,
                  &beta,
                  xv, cublas_data_type, N);

    cudnnAddTensor(*cudnn_handle, &alpha, biasDesc, bias_data+N, &alpha, srcDesc, xv);

    cudnnActivationDescriptor_t activationDesc;
    cudnnCreateActivationDescriptor(&activationDesc);
    
    cudnnSetActivationDescriptor(activationDesc, CUDNN_ACTIVATION_SIGMOID, CUDNN_PROPAGATE_NAN, 0.0f);
    
    cudnnActivationForward(*cudnn_handle, activationDesc, &alpha, srcDesc, xw, &beta, srcDesc, xw_sigmoid);
    
    cudnnOpTensorDescriptor_t elementwiseDesc1;
    cudnnCreateOpTensorDescriptor(&elementwiseDesc1);
    cudnnSetOpTensorDescriptor(elementwiseDesc1, CUDNN_OP_TENSOR_MUL,
                                  cudnn_data_type, CUDNN_NOT_PROPAGATE_NAN);

    cudnnOpTensor(*cudnn_handle, elementwiseDesc1, 
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xw_sigmoid,
                    &beta, srcDesc, xw);

    cudnnOpTensor(*cudnn_handle, elementwiseDesc1,
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xv,
                    &beta, srcDesc, o_data);
    cudaFree(xw);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = static_cast<half *>(i_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto weight_data = static_cast<half *>(weight_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto o_data = static_cast<half *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto bias_data = static_cast<half *>(bias_tmp->getTensorPtr(handle, CUDA_BACKEND));
    half* xw = nullptr;
    cudaMalloc(&xw, 3*M * N * sizeof(half));

    auto cudnn_data_type = CUDNN_DATA_HALF;
    auto cublas_data_type = CUDA_R_16F;

    half* xw_sigmoid = xw + M * N;
    half* xv = xw_sigmoid + M * N;      

    cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
              N, M, K,
              &alpha, 
              weight_data, cublas_data_type, 2*N,
              i_data, cublas_data_type, K,
              &beta,
              xw, cublas_data_type, N);

    cudnnTensorDescriptor_t biasDesc;
    cudnnCreateTensorDescriptor(&biasDesc);
    cudnnSetTensor4dDescriptor(biasDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, 1, N, 1, 1);

    cudnnTensorDescriptor_t srcDesc;
    cudnnCreateTensorDescriptor(&srcDesc);
    cudnnSetTensor4dDescriptor(srcDesc, CUDNN_TENSOR_NCHW, cudnn_data_type, M, N, 1, 1);

    cudnnAddTensor(*cudnn_handle, &alpha, biasDesc, bias_data, &alpha, srcDesc, xw);

    cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                  N, M, K,
                  &alpha,
                  weight_data+N, cublas_data_type, 2*N,
                  i_data, cublas_data_type, K,
                  &beta,
                  xv, cublas_data_type, N);

    cudnnAddTensor(*cudnn_handle, &alpha, biasDesc, bias_data+N, &alpha, srcDesc, xv);

    cudnnActivationDescriptor_t activationDesc;
    cudnnCreateActivationDescriptor(&activationDesc);
    
    cudnnSetActivationDescriptor(activationDesc, CUDNN_ACTIVATION_SIGMOID, CUDNN_PROPAGATE_NAN, 0.0f);
    
    cudnnActivationForward(*cudnn_handle, activationDesc, &alpha, srcDesc, xw, &beta, srcDesc, xw_sigmoid);
    
    cudnnOpTensorDescriptor_t elementwiseDesc1;
    cudnnCreateOpTensorDescriptor(&elementwiseDesc1);
    cudnnSetOpTensorDescriptor(elementwiseDesc1, CUDNN_OP_TENSOR_MUL,
                                  CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);

    cudnnOpTensor(*cudnn_handle, elementwiseDesc1, 
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xw_sigmoid,
                    &beta, srcDesc, xw);

    cudnnOpTensor(*cudnn_handle, elementwiseDesc1,
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xv,
                    &beta, srcDesc, o_data);
    cudaFree(xw);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_SWIGLU_IMPL_CPP__
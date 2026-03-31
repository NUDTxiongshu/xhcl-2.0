#ifndef __ROCM_SWIGLU_IMPL_CPP__
#define __ROCM_SWIGLU_IMPL_CPP__

#include "rocm_swiglu_impl.hpp"
#include "hip/hip_fp16.h"

namespace xhcl {
namespace ops {

//---------------------- rocm_mean_buffer-------------------------------
void xhcl::ops::swiglu_rocm::impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
                                    xhcl::tensor &weight_tensor, xhcl::tensor &bias_tensor,
                                    xhcl::tensor &output_tensor, float beta1) {
  DEBUG("ENTER\n");
  DEBUG("rocm swiglu use tensor!\n");

  auto data_type = input_tensor.t_desc->type;

  auto miopen_handle =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);
  auto rocblas =
      static_cast<rocblas_handle *>((handle.getStream().getSyclQueue())[2]);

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

    auto i_data = static_cast<float *>(i_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto weight_data = static_cast<float *>(weight_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto o_data = static_cast<float *>(o_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto bias_data = static_cast<float *>(bias_tmp->getTensorPtr(handle, ROCM_BACKEND));

    float* xw = nullptr;
    hipMalloc(&xw, 3*M * N * sizeof(float));

    auto miopen_data_type = miopenFloat;
    auto rocblas_data_type = rocblas_datatype_f32_r;

    float* xw_sigmoid = xw + M * N;
    float* xv = xw_sigmoid + M * N;      

    rocblas_gemm_ex(*rocblas, rocblas_operation_none, rocblas_operation_none,
              N, M, K,
              &alpha, 
              weight_data, rocblas_data_type, 2*N,
              i_data, rocblas_data_type, K,
              &beta,
              xw, rocblas_data_type, N,
              xw, rocblas_data_type, N,
              rocblas_data_type,
              rocblas_gemm_algo_standard, 0, 0);

    miopenTensorDescriptor_t srcDesc;
    miopenCreateTensorDescriptor(&srcDesc);
    miopenSet4dTensorDescriptor(srcDesc, miopen_data_type, M, N, 1, 1);

    for (int i = 0; i < M; i++)
      hipMemcpy(xw_sigmoid + i * N, bias_data, N * sizeof(float), hipMemcpyDeviceToDevice);
    hipDeviceSynchronize();
 
    miopenOpTensor(*miopen_handle, miopenTensorOpAdd, &alpha, srcDesc, xw_sigmoid, &alpha, srcDesc, xw, &beta, srcDesc, xw);

    rocblas_gemm_ex(*rocblas, rocblas_operation_none, rocblas_operation_none,
                  N, M, K,
                  &alpha,
                  weight_data+N, rocblas_data_type, 2*N,
                  i_data, rocblas_data_type, K,
                  &beta,
                  xv, rocblas_data_type, N,
                  xv, rocblas_data_type, N,
                  rocblas_data_type,
                  rocblas_gemm_algo_standard, 0, 0);

    for (int i = 0; i < M; i++)
      hipMemcpy(xw_sigmoid + i * N, bias_data + N, N * sizeof(float), hipMemcpyDeviceToDevice);
    hipDeviceSynchronize();
    miopenOpTensor(*miopen_handle, miopenTensorOpAdd, &alpha, srcDesc, xw_sigmoid, &alpha, srcDesc, xv, &beta, srcDesc, xv);

    miopenActivationDescriptor_t activationDesc;
    miopenCreateActivationDescriptor(&activationDesc);
    
    miopenSetActivationDescriptor(activationDesc, miopenActivationLOGISTIC, 0.0, 0.0, 0.0);
    
    miopenActivationForward(*miopen_handle, activationDesc, &alpha, srcDesc, xw, &beta, srcDesc, xw_sigmoid);

    miopenOpTensor(*miopen_handle, miopenTensorOpMul, 
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xw_sigmoid,
                    &beta, srcDesc, xw);

    miopenOpTensor(*miopen_handle, miopenTensorOpMul,
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xv,
                    &beta, srcDesc, o_data);
    
    hipFree(xw);
  } else if (data_type == xhcl::type::FP16) {
    auto i_data = static_cast<half *>(i_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto weight_data = static_cast<half *>(weight_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto o_data = static_cast<half *>(o_tmp->getTensorPtr(handle, ROCM_BACKEND));
    auto bias_data = static_cast<half *>(bias_tmp->getTensorPtr(handle, ROCM_BACKEND));



    half* xw = nullptr;
    hipMalloc(&xw, 3*M * N * sizeof(half));

    half* xw_sigmoid = xw + M * N;
    half* xv = xw_sigmoid + M * N; 

    float alpha = 1.0f;
    float beta = 0.0f;
    half ah = 1.0f;
    half bh = 0.0f;   

    rocblas_gemm_ex(*rocblas, rocblas_operation_none, rocblas_operation_none,
              N, M, K,
              &ah, 
              weight_data, rocblas_datatype_f16_r, 2*N,
              i_data, rocblas_datatype_f16_r, K,
              &bh,
              xw, rocblas_datatype_f16_r, N,
              xw, rocblas_datatype_f16_r, N,
              rocblas_datatype_f16_r,
              rocblas_gemm_algo_standard, 0, 0);

    miopenTensorDescriptor_t srcDesc;
    miopenCreateTensorDescriptor(&srcDesc);
    miopenSet4dTensorDescriptor(srcDesc, miopenHalf, M, N, 1, 1);
    
    for (int i = 0; i < M; i++)
      hipMemcpy(xw_sigmoid + i * N, bias_data, N * sizeof(half), hipMemcpyDeviceToDevice);
    hipDeviceSynchronize();
 
    miopenOpTensor(*miopen_handle, miopenTensorOpAdd, &alpha, srcDesc, xw_sigmoid, &alpha, srcDesc, xw, &beta, srcDesc, xw);

    rocblas_gemm_ex(*rocblas, rocblas_operation_none, rocblas_operation_none,
                  N, M, K,
                  &ah,
                  weight_data+N, rocblas_datatype_f16_r, 2*N,
                  i_data, rocblas_datatype_f16_r, K,
                  &bh,
                  xv, rocblas_datatype_f16_r, N,
                  xv, rocblas_datatype_f16_r, N,
                  rocblas_datatype_f16_r,
                  rocblas_gemm_algo_standard, 0, 0);

    for (int i = 0; i < M; i++)
      hipMemcpy(xw_sigmoid + i * N, bias_data + N, N * sizeof(half), hipMemcpyDeviceToDevice);
    hipDeviceSynchronize();

    miopenOpTensor(*miopen_handle, miopenTensorOpAdd, &alpha, srcDesc, xw_sigmoid, &alpha, srcDesc, xv, &beta, srcDesc, xv);

    miopenActivationDescriptor_t activationDesc;
    miopenCreateActivationDescriptor(&activationDesc);
    
    miopenSetActivationDescriptor(activationDesc, miopenActivationLOGISTIC, 0.0, 0.0, 0.0);
    
    miopenActivationForward(*miopen_handle, activationDesc, &alpha, srcDesc, xw, &beta, srcDesc, xw_sigmoid);

    miopenOpTensor(*miopen_handle, miopenTensorOpMul, 
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xw_sigmoid,
                    &beta, srcDesc, xw);

    miopenOpTensor(*miopen_handle, miopenTensorOpMul,
                    &alpha, srcDesc, xw,
                    &alpha, srcDesc, xv,
                    &beta, srcDesc, o_data);

    hipFree(xw);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_SWIGLU_IMPL_CPP__
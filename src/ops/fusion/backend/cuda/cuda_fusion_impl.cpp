#ifndef __CUDA_FUSION_IMPL_CPP__
#define __CUDA_FUSION_IMPL_CPP__

#include "cuda_fusion_impl.hpp"

namespace xhcl {
namespace ops {

// Helper function to get CUDA data type
template <typename T>
cublasDataType_t getCudaDataType();

template <>
cublasDataType_t getCudaDataType<float>() {
  return CUDA_R_32F;  // For float
}

template <>
cublasDataType_t getCudaDataType<double>() {
  return CUDA_R_64F;  // For double
}

template <>
cublasDataType_t getCudaDataType<__half>() {
  return CUDA_R_16F;  // For half-precision
}

// not impl now
void addmm_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0,
                      xhcl::tensor &input1, xhcl::tensor &input2,
                      xhcl::tensor &output, void *alpha, void *beta) {
  DEBUG("cuda addmm_impl use tensor!\n");
  auto data_type = input1.t_desc->type;
  auto cublas_handle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);
  auto cudnn_handle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
  cudnnTensorDescriptor_t *biasDesc = cudnn_desc_create(input0);
  cudnnTensorDescriptor_t *outputDesc = cudnn_desc_create(output);
  auto l_dims = input1.t_desc->dims;
  auto r_dims = input2.t_desc->dims;
  auto o_dims = output.t_desc->dims;

  auto l_tmp = static_cast<tensor_data *>(input1.ts_data);
  auto r_tmp = static_cast<tensor_data *>(input2.ts_data);
  auto o_tmp = static_cast<tensor_data *>(output.ts_data);
  auto b_tmp = static_cast<tensor_data *>(input0.ts_data);

  auto l_data = static_cast<void *>(l_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto r_data = static_cast<void *>(r_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto o_data = static_cast<void *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto b_data = static_cast<void *>(b_tmp->getTensorPtr(handle, CUDA_BACKEND));

  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3];
  auto cuda_data_type = CUDA_R_32F;

  if (data_type == xhcl::type::FP16) {
    cuda_data_type = CUDA_R_16F;
  }
  float default_alpha = 1.0f;
  float default_beta = 0.0f;

  float *input_alpha = static_cast<float *>(alpha);
  float *input_beta = static_cast<float *>(beta);

  const float *real_alpha = alpha == nullptr ? &default_alpha : input_alpha;
  const float *real_beta = beta == nullptr ? &default_beta : input_beta;

  cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, real_alpha,
                r_data, cuda_data_type, N, l_data, cuda_data_type, K, real_beta,
                o_data, cuda_data_type, N);
  cudaDeviceSynchronize();

  (cudnnAddTensor(*cudnn_handle, real_alpha, *biasDesc, b_data, real_alpha,
                  *outputDesc, o_data));

  (cudnnDestroyTensorDescriptor(*outputDesc));
  (cudnnDestroyTensorDescriptor(*biasDesc));
  delete outputDesc;
  delete biasDesc;
}

void bmm_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0,
                    xhcl::tensor &input1, xhcl::tensor &input2,
                    xhcl::tensor &output, void *alpha, void *beta) {
  auto data_type = input1.t_desc->type;
  // Create cuBLAS handle
  cublasHandle_t *cublas_handle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  // Scaling factors

  // Allocate device memory for A, B, and C
  float alpha_1 = 1.0f;
  float beta_1 = 0.0f;
  half alpha_2 = static_cast<half>(1.0f);
  half beta_2 = static_cast<half>(0.0f);
  void *alpha_final = nullptr;
  void *beta_final = nullptr;
  if (data_type == xhcl::type::FP16) {
    alpha_final = &alpha_2;
    beta_final = &beta_2;
  } else {
    alpha_final = &alpha_1;
    beta_final = &beta_1;
  }
  auto A_tmp = static_cast<tensor_data *>(input0.ts_data);
  auto B_tmp = static_cast<tensor_data *>(input1.ts_data);
  auto C_tmp = static_cast<tensor_data *>(output.ts_data);
  auto cuda_data_type = CUDA_R_32F;

  if (data_type == xhcl::type::FP16) {
    cuda_data_type = CUDA_R_16F;
  }
  auto batchCount = input0.t_desc->dims[0];
  auto M = input0.t_desc->dims[2];
  auto K = input0.t_desc->dims[3];
  auto N = input1.t_desc->dims[3];

  auto d_A = (A_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto d_B = (B_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto d_C = (C_tmp->getTensorPtr(handle, CUDA_BACKEND));

  auto d_A_32 = static_cast<float *>(d_A);
  auto d_B_32 = static_cast<float *>(d_B);
  auto d_C_32 = static_cast<float *>(d_C);

  auto d_A_16 = static_cast<half *>(d_A);
  auto d_B_16 = static_cast<half *>(d_B);
  auto d_C_16 = static_cast<half *>(d_C);

  // Array of pointers for batched multiplication
  void **A_array = new void *[batchCount];
  void **B_array = new void *[batchCount];
  void **C_array = new void *[batchCount];
  if (data_type == xhcl::type::FP16) {
    for (int i = 0; i < batchCount; i++) {
      A_array[i] = d_A_16 + i * M * K;
      B_array[i] = d_B_16 + i * K * N;
      C_array[i] = d_C_16 + i * M * N;
    }
  } else {
    for (int i = 0; i < batchCount; i++) {
      A_array[i] = d_A_32 + i * M * K;
      B_array[i] = d_B_32 + i * K * N;
      C_array[i] = d_C_32 + i * M * N;
    }
  }

  // Allocate memory for the device-side pointer arrays
  void **d_A_array;
  void **d_B_array;
  void **d_C_array;
  // TODO(hqc)
  cudaMalloc(&d_A_array, batchCount * sizeof(void *));
  cudaMalloc(&d_B_array, batchCount * sizeof(void *));
  cudaMalloc(&d_C_array, batchCount * sizeof(void *));

  // Copy pointer arrays to the device
  cudaMemcpy(d_A_array, A_array, batchCount * sizeof(void *),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_B_array, B_array, batchCount * sizeof(void *),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_C_array, C_array, batchCount * sizeof(void *),
             cudaMemcpyHostToDevice);
  // Call cuBLAS function for batched GEMM
  cublasGemmBatchedEx(
      *cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,  // No transpose
      N, M, K,                                   // Matrix dimensions
      alpha_final,                               // Alpha
      reinterpret_cast<void **>(d_B_array), cuda_data_type, N,  // A
      reinterpret_cast<void **>(d_A_array), cuda_data_type, K,  // B
      beta_final,                                               // Beta
      reinterpret_cast<void **>(d_C_array), cuda_data_type, N,  // C
      batchCount,            // Number of matrices in the batch
      cuda_data_type,        // Compute data type
      CUBLAS_GEMM_DEFAULT);  // Default algorithm

  // Synchronize device
  cudaDeviceSynchronize();

  // Cleanup
  cudaFree(d_A_array);
  cudaFree(d_B_array);
  cudaFree(d_C_array);
  delete[] A_array;
  delete[] B_array;
  delete[] C_array;

  // Destroy cuBLAS handle
}

}  // namespace ops
}  // namespace xhcl

#endif  // #define __CUDA_FUSION_IMPL_CPP__

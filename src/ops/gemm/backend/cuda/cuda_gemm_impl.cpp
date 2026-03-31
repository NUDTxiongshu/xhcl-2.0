#ifndef __CUDA_GEMM_IMPL_CPP__
#define __CUDA_GEMM_IMPL_CPP__

#include "cuda_gemm_impl.hpp"

namespace xhcl {
namespace ops {

void gemm_cuda::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                     xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                     void *alpha, void *beta) {
  DEBUG("cuda gemm_impl use tensor!\n");
  auto data_type = tensor_l.t_desc->type;
  auto cublas_handle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  auto l_dims = tensor_l.t_desc->dims;
  auto r_dims = tensor_r.t_desc->dims;
  auto o_dims = tensor_out.t_desc->dims;

  auto l_tmp = static_cast<tensor_data *>(tensor_l.ts_data);
  auto r_tmp = static_cast<tensor_data *>(tensor_r.ts_data);
  auto o_tmp = static_cast<tensor_data *>(tensor_out.ts_data);

  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3];
  
  if (data_type == xhcl::type::FP32) {
    auto l_data = static_cast<float *>(l_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto r_data = static_cast<float *>(r_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto o_data = static_cast<float *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));

    auto cuda_data_type = CUDA_R_32F;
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
  } else if (data_type == xhcl::type::FP16) {
    auto l_data = static_cast<half *>(l_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto r_data = static_cast<half *>(r_tmp->getTensorPtr(handle, CUDA_BACKEND));
    auto o_data = static_cast<half *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));

    auto cuda_data_type = CUDA_R_16F;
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
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_GEMM_IMPL_CPP__

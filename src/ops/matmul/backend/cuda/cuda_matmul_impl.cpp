#ifndef __CUDA_MATMUL_IMPL_CPP__
#define __CUDA_MATMUL_IMPL_CPP__

#include "cuda_matmul_impl.hpp"

namespace xhcl {
namespace ops {

void matmul_cuda::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                       xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                       void *alpha0, void *alpha1, void *beta) {
  DEBUG("cuda matmul_impl use tensor!\n");
  auto data_type = tensor_l.t_desc->type;
  auto cublas_handle =
      static_cast<cublasHandle_t *>((handle.getStream().getSyclQueue())[2]);

  auto l_dims = tensor_l.t_desc->dims;
  auto r_dims = tensor_r.t_desc->dims;
  auto o_dims = tensor_out.t_desc->dims;

  auto l_tmp = static_cast<tensor_data *>(tensor_l.ts_data);
  auto r_tmp = static_cast<tensor_data *>(tensor_r.ts_data);
  auto o_tmp = static_cast<tensor_data *>(tensor_out.ts_data);

  auto l_data = static_cast<float *>(l_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto r_data = static_cast<float *>(r_tmp->getTensorPtr(handle, CUDA_BACKEND));
  auto o_data = static_cast<float *>(o_tmp->getTensorPtr(handle, CUDA_BACKEND));

  const int M = l_dims[2];
  const int K = l_dims[3];
  const int N = r_dims[3];

  auto cuda_data_type = CUDA_R_32F;
  float default_alpha = 1.0f;
  float default_beta = 0.0f;

  float *input_alpha = static_cast<float *>(alpha0);
  float *input_beta = static_cast<float *>(beta);

  const float *real_alpha = alpha0 == nullptr ? &default_alpha : input_alpha;
  const float *real_beta = beta == nullptr ? &default_beta : input_beta;

  cublasSgemmEx(*cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, real_alpha,
                r_data, cuda_data_type, N, l_data, cuda_data_type, K, real_beta,
                o_data, cuda_data_type, N);
  cudaDeviceSynchronize();
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MATMUL_IMPL_CPP__

#ifndef __ROCM_LINEAR_IMPL_CPP__
#define __ROCM_LINEAR_IMPL_CPP__

#include "rocm_linear_impl.hpp"

namespace xhcl {
namespace ops {

void linear_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                       xhcl::tensor &output, xhcl::tensor &weight,
                       xhcl::tensor &bias, bool aten_linear_option) {

  const size_t inputSize = input.t_desc->size;
  const size_t outputSize = output.t_desc->size;
  auto dtype = input.t_desc->type;

  rocblas_handle *rocblas =
      static_cast<rocblas_handle *>((handle.getStream().getSyclQueue())[2]);

  auto rocm_data_type = rocblas_datatype_f32_r;
  if (dtype == xhcl::type::FP16) {
    rocm_data_type = rocblas_datatype_f16_r;
  }

  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_weight = (static_cast<tensor_data *>(weight.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_bias = (static_cast<tensor_data *>(bias.ts_data)
                      ->getTensorPtr(handle, ROCM_BACKEND));

  const float alpha = 1.0f, beta = 0.0f;

  // y = alpha * W * x + beta * bias
  const rocblas_int lda = outputSize;
  const rocblas_int ldb = inputSize;
  const rocblas_int ldc = outputSize;
  rocblas_gemm_ex(*rocblas, 
                rocblas_operation_none, 
                rocblas_operation_none, 
                outputSize, 1, inputSize, 
                &alpha,
                d_weight, rocm_data_type, lda, 
                d_input, rocm_data_type, ldb, 
                &alpha,
                d_bias, rocm_data_type, ldc, 
                d_output, rocm_data_type, ldc, 
                rocm_data_type,
                rocblas_gemm_algo_standard, 0, 0);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_NORMALIZATION_IMPL_CPP__

#ifndef __SYCL_GEMM_IMPL_CPP__
#define __SYCL_GEMM_IMPL_CPP__

#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace ops {

void gemm_sycl::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                     xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                     void *alpha, void *beta) {
  DEBUG("sycl gemm_base use tensor!\n");
  auto data_type = tensor_l.t_desc->type;
  auto sycl_queue =
      static_cast<::sycl::queue *>((handle.getStream().getSyclQueue())[0]);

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
    auto l_data = sycl_buffer_reinterpret<float>(handle, l_tmp);
    auto r_data = sycl_buffer_reinterpret<float>(handle, r_tmp);
    auto o_data = sycl_buffer_reinterpret<float>(handle, o_tmp);
    gemm_base::gemm_fp32(handle, &l_data, &r_data, &o_data, M, N, K, alpha,
                         beta);
  } else if (data_type == xhcl::type::FP16) {
    auto l_data = sycl_buffer_reinterpret<::sycl::half>(handle, l_tmp);
    auto r_data = sycl_buffer_reinterpret<::sycl::half>(handle, r_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::half>(handle, o_tmp);
    gemm_base::gemm_fp16(handle, &l_data, &r_data, &o_data, M, N, K, alpha,
                         beta);
  } else if (data_type == xhcl::type::INT8) {
    auto l_data = sycl_buffer_reinterpret<int8_t>(handle, l_tmp);
    auto r_data = sycl_buffer_reinterpret<int8_t>(handle, r_tmp);
    auto o_data = sycl_buffer_reinterpret<int8_t>(handle, o_tmp);
    gemm_base::gemm_int8(handle, &l_data, &r_data, &o_data, M, N, K, alpha,
                         beta);
  } else if (data_type == xhcl::type::BF16) {
    auto l_data = sycl_buffer_reinterpret<::sycl::ext::oneapi::bfloat16>(handle, l_tmp);
    auto r_data = sycl_buffer_reinterpret<::sycl::ext::oneapi::bfloat16>(handle, r_tmp);
    auto o_data = sycl_buffer_reinterpret<::sycl::ext::oneapi::bfloat16>(handle, o_tmp);
    gemm_base::gemm_bf16(handle, &l_data, &r_data, &o_data, M, N, K, alpha,
                         beta);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_GEMM_IMPL_CPP__

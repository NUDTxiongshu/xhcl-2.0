#ifndef __SYCL_MATMUL_IMPL_CPP__
#define __SYCL_MATMUL_IMPL_CPP__

#include "sycl_matmul_impl.hpp"

namespace xhcl {
namespace ops {

void matmul_sycl::impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
                       xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
                       void *alpha0, void *alpha1, void *beta) {
  DEBUG("sycl matmul use tensor!\n");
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

    matmul_base::matmul_fp32(handle, &l_data, &r_data, &o_data, M, N, K, alpha0,
                             alpha1, beta);
  } else if (data_type == xhcl::type::FP16) {
    // matmul::matmul_align_fp16(
    //     handle, l_data, r_data, o_data, M, N, K, alpha0, alpha1, beta);
  }
}

}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MATMUL_IMPL_CPP__

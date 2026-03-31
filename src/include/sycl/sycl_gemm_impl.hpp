#ifndef __SYCL_GEMM_IMPL_HPP__
#define __SYCL_GEMM_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {
// SYCL is the base impl

class gemm_sycl : public gemm_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out, void *alpha,
            void *beta) override;
  static std::unique_ptr<gemm_factor> creator() {
    return std::make_unique<gemm_sycl>();
  }
};

namespace gemm_base {
void gemm_fp32(xhcl::handle &handle, ::sycl::buffer<float> *A_buf,
               ::sycl::buffer<float> *B_buf, ::sycl::buffer<float> *C_buf,
               int M, int N, int K, void *alpha, void *beta);

void gemm_fp16(xhcl::handle &handle, ::sycl::buffer<::sycl::half> *A_buf,
               ::sycl::buffer<::sycl::half> *B_buf,
               ::sycl::buffer<::sycl::half> *C_buf, int M, int N, int K,
               void *alpha, void *beta);

void gemm_int8(xhcl::handle &handle, ::sycl::buffer<int8_t> *A_buf,
               ::sycl::buffer<int8_t> *B_buf, ::sycl::buffer<int8_t> *C_buf,
               int M, int N, int K, void *alpha, void *beta);

void gemm_bf16(xhcl::handle &handle,
               ::sycl::buffer<::sycl::ext::oneapi::bfloat16> *A_buf,
               ::sycl::buffer<::sycl::ext::oneapi::bfloat16> *B_buf,
               ::sycl::buffer<::sycl::ext::oneapi::bfloat16> *C_buf, int M,
               int N, int K, void *alpha, void *beta);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_GEMM_IMPL_HPP__

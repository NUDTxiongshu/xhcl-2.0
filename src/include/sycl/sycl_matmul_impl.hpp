#ifndef __SYCL_MATMUL_IMPL_HPP__
#define __SYCL_MATMUL_IMPL_HPP__

#include "src_common.hpp"
#include "sycl_common_impl.hpp"

namespace xhcl {
namespace ops {
// SYCL is the base impl
class matmul_sycl : public matmul_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out,
            void *alpha0, void *alpha1, void *beta) override;
  static std::unique_ptr<matmul_factor> creator() {
    return std::make_unique<matmul_sycl>();
  }
};

namespace matmul_base {
void matmul_fp32(xhcl::handle &handle, ::sycl::buffer<float> *A_buf,
                 ::sycl::buffer<float> *B_buf, ::sycl::buffer<float> *C_buf,
                 int M, int N, int K, void *alpha0, void *alpha1, void *beta);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __SYCL_MATMUL_IMPL_HPP__

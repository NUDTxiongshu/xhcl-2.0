#ifndef __ONEAPI_GEMM_IMPL_HPP__
#define __ONEAPI_GEMM_IMPL_HPP__

#include "oneapi_common_impl.hpp"
#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace ops {

class gemm_oneapi : public gemm_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out, void *alpha,
            void *beta) override;
  static std::unique_ptr<gemm_factor> creator() {
    return std::make_unique<gemm_oneapi>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_GEMM_IMPL_HPP__

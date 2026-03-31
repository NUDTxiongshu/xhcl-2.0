#ifndef __ROCM_GEMM_IMPL_HPP__
#define __ROCM_GEMM_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_gemm_impl.hpp"

namespace xhcl {
namespace ops {

class gemm_rocm : public gemm_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &tensor_l,
            xhcl::tensor &tensor_r, xhcl::tensor &tensor_out, void *alpha,
            void *beta) override;
  static std::unique_ptr<gemm_factor> creator() {
    return std::make_unique<gemm_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_GEMM_IMPL_HPP__

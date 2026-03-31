#ifndef __ROCM_GEMV_IMPL_HPP__
#define __ROCM_GEMV_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_gemv_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice

class gemv_rocm : public gemv_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &x_tensor,
            xhcl::tensor &A_tensor, xhcl::tensor &y_tensor) override;
  static std::unique_ptr<gemv_factor> creator() {
    return std::make_unique<gemv_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_GEMV_IMPL_HPP__

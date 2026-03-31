#ifndef __ONEAPI_GEMV_IMPL_HPP__
#define __ONEAPI_GEMV_IMPL_HPP__

#include "oneapi_common_impl.hpp"
#include "sycl_gemv_impl.hpp"

namespace xhcl {
namespace ops {

// ONEAPI is the second choice

class gemv_oneapi : public gemv_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &x_tensor,
            xhcl::tensor &A_tensor, xhcl::tensor &y_tensor) override;
  static std::unique_ptr<gemv_factor> creator() {
    return std::make_unique<gemv_oneapi>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_GEMV_IMPL_HPP__

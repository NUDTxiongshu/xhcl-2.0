#ifndef __ONEAPI_LINEAR_IMPL_HPP__
#define __ONEAPI_LINEAR_IMPL_HPP__

#include "src_common.hpp"
#include "oneapi_common_impl.hpp"

namespace xhcl {
namespace ops {

// ONEAPI is the base impl.

class linear_oneapi : public linear_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &weight, xhcl::tensor &bias,
            bool aten_linear_option) override;
  static std::unique_ptr<linear_factor> creator() {
    return std::make_unique<linear_oneapi>();
  }
};
}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_LINEAR_IMPL_HPP__

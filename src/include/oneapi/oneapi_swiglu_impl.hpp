#ifndef __ONEAPI_SWIGLU_IMPL_HPP__
#define __ONEAPI_SWIGLU_IMPL_HPP__

#include "oneapi_common_impl.hpp"
#include "src_common.hpp"

namespace xhcl {
namespace ops {

class swiglu_oneapi : public swiglu_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &weight,
            xhcl::tensor &bias, xhcl::tensor &output, float beta) override;
  static std::unique_ptr<swiglu_factor> creator() {
    return std::make_unique<swiglu_oneapi>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_SWIGLU_IMPL_HPP__

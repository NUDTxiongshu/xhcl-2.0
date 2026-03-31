#ifndef __ONEAPI_ACTIVATION_IMPL_HPP__
#define __ONEAPI_ACTIVATION_IMPL_HPP__

#include "src_common.hpp"
#include "oneapi_common_impl.hpp"

namespace xhcl {
namespace ops {


class relu_oneapi : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<relu_oneapi>();
  }
};

class sigmoid_oneapi : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<sigmoid_oneapi>();
  }
};

class tanh_oneapi : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<tanh_oneapi>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_ACTIVATION_IMPL_HPP__

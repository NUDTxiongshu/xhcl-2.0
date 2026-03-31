#ifndef __ROCM_ACTIVATION_IMPL_HPP__
#define __ROCM_ACTIVATION_IMPL_HPP__

#include "src_common.hpp"
#include "rocm_common_impl.hpp"

namespace xhcl {
namespace ops {


class relu_rocm : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<relu_rocm>();
  }
};

class sigmoid_rocm : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<sigmoid_rocm>();
  }
};

class tanh_rocm : public activation_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::op_t runway,
            xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
            void *alpha, void *beta) override;
  static std::unique_ptr<activation_factor> creator() {
    return std::make_unique<tanh_rocm>();
  }
};


}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_ACTIVATION_IMPL_HPP__

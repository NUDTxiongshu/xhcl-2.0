#ifndef __ONEAPI_NORMALIZATION_IMPL_HPP__
#define __ONEAPI_NORMALIZATION_IMPL_HPP__

#include "sycl_normalization_impl.hpp"
#include "oneapi_common_impl.hpp"

namespace xhcl {
namespace ops {

// ONEAPI is the second choice
class layernormal_oneapi : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &gamma, xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<layernormal_oneapi>();
  }
};

class batchnormal_oneapi : public normalization_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input,
            xhcl::tensor &output, xhcl::tensor &gamma,
            xhcl::tensor &beta, xhcl::tensor &running_mean,
            xhcl::tensor &running_var, void *tmp_device,
            float epsilon) override;
  static std::unique_ptr<normalization_factor> creator() {
    return std::make_unique<batchnormal_oneapi>();
  }
};
}  // namespace ops
}  // namespace xhcl

#endif  // __ONEAPI_NORMALIZATION_IMPL_HPP__

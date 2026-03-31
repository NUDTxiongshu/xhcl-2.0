#ifndef __ROCM_LINEAR_IMPL_HPP__
#define __ROCM_LINEAR_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_linear_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice

class linear_rocm : public linear_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
            xhcl::tensor &weight, xhcl::tensor &bias,
            bool aten_linear_option) override;
  static std::unique_ptr<linear_factor> creator() {
    return std::make_unique<linear_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_LINEAR_IMPL_HPP__

#ifndef __ROCM_IAMAX_IMPL_HPP__
#define __ROCM_IAMAX_IMPL_HPP__

#include "rocm_common_impl.hpp"
#include "sycl_iamax_impl.hpp"

namespace xhcl {
namespace ops {

// ROCM is the second choice;

class iamax_rocm : public iamax_factor {
 public:
  void impl(xhcl::handle &handle, xhcl::tensor &input_tensor,
            xhcl::tensor &output_tensor, void *_temp_mem_device) override;
  static std::unique_ptr<iamax_factor> creator() {
    return std::make_unique<iamax_rocm>();
  }
};

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MAX_POOL_IMPL_HPP__
